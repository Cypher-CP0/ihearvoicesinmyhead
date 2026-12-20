"""No microphone or downloaded weights required. Run with the speech environment."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import engine
from qwen_voice import QwenVoice


class LiveTests(unittest.TestCase):
    def test_english_tokens_keep_contractions_and_punctuation(self):
        tokens = [" I", "'", "m", " speak", "ing", " Japan", "ese", "."]
        words = engine.english_words(tokens, [i / 8 for i in range(8)], [0.125] * 8, 1.0)
        self.assertEqual(words, [engine.Word(" I'm", 0, 0.375),
                                 engine.Word(" speaking", 0.375, 0.625),
                                 engine.Word(" Japanese.", 0.625, 1.0)])

    def test_failed_english_process_retries_same_audio_with_whisper(self):
        pipeline = engine.Pipeline.__new__(engine.Pipeline)
        worker = pipeline.english = Mock()
        worker.decode.side_effect = BrokenPipeError()
        pipeline.asr = Mock()
        pipeline.asr.transcribe.return_value = ([SimpleNamespace(avg_logprob=-0.3, text="hello")], None)
        mic = np.ones(16000, np.float32)
        with patch.object(engine.logging, "warning"):
            self.assertEqual(pipeline.transcribe(mic, "en"), "hello")
        self.assertIs(pipeline.asr.transcribe.call_args.args[0], mic)
        worker.close.assert_called_once()
        self.assertIsNone(pipeline.english)

    def test_english_worker_never_receives_japanese_audio(self):
        pipeline = engine.Pipeline.__new__(engine.Pipeline)
        pipeline.english = Mock()
        pipeline.asr = Mock()
        pipeline.asr.transcribe.return_value = ([], None)
        self.assertEqual(pipeline.timed_words(np.zeros(16000), "ja"), [])
        pipeline.english.decode.assert_not_called()

    def test_english_checks_more_often_without_dropping_the_tail(self):
        with patch.object(engine, "get_vad_model"):
            segment = engine.Segmenter(early=True, fast_english=True)
        scores = np.array([1] * 162 + [0] * 11)
        segment.vad.run.return_value = scores, segment.h, segment.c
        pcm = np.arange(len(scores) * 512, dtype=np.float32)
        parts = list(segment.feed(pcm))
        self.assertEqual([len(p.audio) // 512 for p in parts], [80, 80, 5])
        np.testing.assert_array_equal(np.concatenate([p.audio for p in parts]), pcm[:165 * 512])

    def test_call_idiom_changes_only_the_translation_prompt(self):
        self.assertEqual(engine.meeting_terms("How is the audio on your side?"),
                         "How is the audio over there?")
        self.assertEqual(engine.meeting_terms("I'm on your side."), "I'm on your side.")

    def test_quiet_turn_after_loud_speech_keeps_onset(self):
        with patch.object(engine, "get_vad_model"):
            segment = engine.Segmenter()

        def feed(scores):
            segment.vad.run.return_value = np.array(scores), np.ones_like(segment.h), np.ones_like(segment.c)
            return list(segment.feed(np.ones(len(scores) * 512, np.float32)))

        feed([1] * 12 + [0] * 10)
        self.assertFalse(segment.h.any() or segment.c.any())
        feed([0] * 16)
        self.assertFalse(segment.h.any() or segment.c.any())
        second, = feed([0.48] * 6 + [0] * 10)
        self.assertEqual(len(second.audio), (12 + 6 + 10) * 512)

    def test_token_timing_jitter_does_not_force_an_early_split(self):
        words = [engine.Word(" same", 1.1, 1.52), engine.Word(" thing", 1.68, 2.1)]
        self.assertEqual(engine.clause_end(words, 0, 2.56, "en"), 0)

    def test_translation_prefetch_keeps_both_channels_in_order(self):
        pending = engine.queue.Queue()
        pipeline = Mock()
        pipeline.recognize_and_translate.side_effect = [("one", "一"), ("二", "two"), ("three", "三")]
        for i in range(4):
            phrase = engine.Phrase([np.zeros(16000)])
            phrase.decide(cancelled=i == 1)
            pending.put((int(i == 2), phrase))
        pending.put(None)
        results = engine.recognized_phrases(pipeline, ["en", "ja"], pending)
        self.assertEqual([(src, result[:2]) for src, _, _, result in engine.prefetch_phrases(results)],
                         [(0, ("one", "一")), (1, ("二", "two")), (0, ("three", "三"))])

    def test_prefetch_propagates_recognition_failure(self):
        def failing():
            yield "first"
            raise ValueError("transcription failed")

        results = engine.prefetch_phrases(failing())
        self.assertEqual(next(results), "first")
        with self.assertRaisesRegex(ValueError, "transcription failed"):
            next(results)

    def test_disconnected_input_cancels_unconfirmed_pause(self):
        candidate = engine.Phrase([np.zeros(16000)])
        pending = engine.queue.Queue()
        with patch.object(engine.sys, "stdin") as stream:
            stream.buffer.read.return_value = b""
            engine.capture([SimpleNamespace(candidate=candidate)], pending)
        self.assertTrue(candidate.decided.is_set() and candidate.cancelled)
        self.assertIsNone(pending.get_nowait())

    def test_short_pause_cancels_early_result_without_losing_words(self):
        with patch.object(engine, "get_vad_model"):
            segment = engine.Segmenter(early=True)

        def feed(scores):
            segment.vad.run.return_value = np.array(scores), segment.h, segment.c
            return list(segment.feed(np.ones(len(scores) * 512, np.float32)))

        early, = feed([1] * 6 + [0] * 3)
        self.assertFalse(early.decided.is_set())
        final, = feed([1] * 6 + [0] * 10)
        self.assertTrue(early.decided.is_set() and early.cancelled)
        self.assertTrue(final.decided.is_set() and not final.cancelled)
        self.assertEqual(len(final.audio), 18 * 512)

    def test_continuous_window_flushes_even_a_one_frame_tail(self):
        with patch.object(engine, "get_vad_model"):
            segment = engine.Segmenter(early=True)
        scores = np.array([1] * 193 + [0] * 12)
        segment.vad.run.return_value = scores, segment.h, segment.c
        audio = np.arange(len(scores) * 512, dtype=np.float32)
        first, second, final = segment.feed(audio)
        self.assertEqual(len(first.audio), 80 * 512)
        self.assertEqual(len(second.audio), 112 * 512)
        self.assertTrue(first.more and second.more)
        self.assertFalse(final.more)
        self.assertTrue(final.decided.is_set())
        self.assertFalse(final.cancelled)
        np.testing.assert_array_equal(np.concatenate([first.audio, second.audio, final.audio]), audio[:196 * 512])

    def test_early_pass_keeps_audio_if_no_clause_is_ready(self):
        audio = np.ones(80 * 512, np.float32)
        phrase = engine.Phrase([audio], more=True)
        pipeline = Mock()
        pipeline.timed_words.return_value = [
            SimpleNamespace(start=0, end=1.5, word=" The"),
            SimpleNamespace(start=1.5, end=2.5, word=" speaker"),
        ]
        result, context = engine.live_result(pipeline, "en", phrase, None)
        self.assertIsNone(result)
        np.testing.assert_array_equal(context[0], audio)
        self.assertEqual(context[1], 0)

    def test_incomplete_english_preview_is_never_sent_for_translation(self):
        pipeline = Mock()
        pipeline.timed_words.return_value = [
            engine.Word(" Please", 0, 0.5), engine.Word(" review", 0.5, 1),
            engine.Word(" the", 1, 1.3), engine.Word(" rep", 1.3, 1.7),
        ]
        pending = engine.queue.Queue()
        phrase = engine.Phrase([np.ones(32000, np.float32)], more=True)
        phrase.decide()
        pending.put((0, phrase))
        pending.put(None)
        result, = engine.recognized_phrases(pipeline, ["en", "ja"], pending)
        self.assertEqual(result[3], ("Please review the…", None, None, None))
        pipeline.translate.assert_not_called()

    def test_partial_word_is_redecoded_and_context_is_not_repeated(self):
        def word(start, end, text):
            return SimpleNamespace(start=start, end=end, word=text)

        pipeline = Mock()
        pipeline.translate = {"en": lambda text: text}
        pipeline.timed_words.side_effect = [
            [word(0, 1.5, " The meeting"), word(1.5, 2.4, " ended."),
             word(2.5, 3.0, " Send"), word(3.0, 3.5, " rep-")],
            [word(0, 0.7, " meeting"), word(0.7, 1.6, " ended,"),
             word(1.7, 2.0, " Send"), word(2.1, 2.8, " reports.")],
        ]
        phrase = engine.Phrase([np.ones(56000, np.float32)], more=True)
        first, context = engine.live_result(pipeline, "en", phrase, None)
        self.assertEqual(first[0], "The meeting ended.")
        last = engine.Phrase([np.ones(16000, np.float32)])
        final, context = engine.live_result(pipeline, "en", last, context)
        self.assertEqual(final[0], "Send reports.")
        self.assertIsNone(context)

    def test_intentional_repetition_survives_overlap(self):
        words = [SimpleNamespace(start=i / 5, end=(i + 1) / 5, word=" yes") for i in range(3)]
        self.assertEqual(engine.next_word(words, 0.4, [" yes", " yes"]), 2)
        self.assertEqual(engine.next_word(words[2:], 0.4, [" yes"]), 0)

    def test_new_word_straddling_an_uncertain_boundary_survives(self):
        words = [SimpleNamespace(start=0.2, end=0.7, word=" old"),
                 SimpleNamespace(start=0.7, end=1.18, word=" information")]
        self.assertEqual(engine.next_word(words, 1, [" different"]), 1)

    def test_dependent_clause_keeps_its_subject(self):
        words = [SimpleNamespace(start=i / 3, end=(i + 1) / 3, word=" " + word)
                 for i, word in enumerate("If I keep talking about what we did yesterday and then".split())]
        self.assertEqual(engine.clause_end(words[:8], 0, 2.7, "en"), 0)
        self.assertEqual(engine.clause_end(words, 0, 3.7, "en"), 9)

    def test_empty_recognition_retries_recent_audio_and_recovers_last_word(self):
        pipeline = Mock()
        pipeline.translate = {"en": str}
        pipeline.timed_words.side_effect = [[], [SimpleNamespace(start=5.7, end=6.3, word=" tomorrow.")]]
        audio = np.arange(10 * engine.RATE, dtype=np.float32)
        result, carry = engine.live_result(pipeline, "en", engine.Phrase([audio], more=True), None)
        self.assertIsNone(result)
        np.testing.assert_array_equal(carry[0], audio[-6 * engine.RATE:])
        last = engine.Phrase([np.zeros(engine.RATE)])
        result, carry = engine.live_result(pipeline, "en", last, carry)
        self.assertEqual(result[0], "tomorrow.")
        self.assertIsNone(carry)

    def test_clause_window_progresses_even_with_early_punctuation(self):
        words = [SimpleNamespace(start=i, end=i + 1, word=" word") for i in range(9)]
        words[3].word = " word."
        cut = engine.clause_end(words, 1.6, 9.5, "en")
        self.assertGreaterEqual(words[cut - 1].end, 5)
        self.assertLess(cut, len(words))

    def test_japanese_overlap_without_spaces(self):
        words = [SimpleNamespace(start=i / 2, end=(i + 1) / 2, word=w)
                 for i, w in enumerate(["会議", "です。", "次の", "議題", "です。", "はい"])]
        self.assertEqual(engine.next_word(words, 1.0, ["会議", "です。"]), 2)
        self.assertEqual(engine.clause_end(words, 0, 3.2, "ja"), 5)
        breaks = engine.japanese_breaks("もう少し大きくしましょう")
        self.assertNotIn(3, breaks)
        self.assertIn(4, breaks)

    def test_long_voice_prompts_preserve_all_text(self):
        for language, text in [
            ("en", "こんにちは。画面を共有してください。次の議題について説明をお願いします。" * 5),
            ("en", "さまざまな状況で正しく動作することを確認しています" * 4),
            ("ja", "A" * 242),
            ("ja", "Please show me the latest changes. We need the final version by tomorrow. " * 4),
        ]:
            parts = list(engine.speech_parts(text, language))
            self.assertGreater(len(parts), 1)
            self.assertEqual("".join("".join(parts).split()), "".join(text.split()))
            self.assertLessEqual(max(map(len, parts)), 46 if language == "en" else 105)

    def test_spoken_japanese_prefers_punctuation_over_an_internal_space(self):
        phrase = "なぜなら 耳を傾けている人々が 会話の全てを フォローできるようにしなくてはいけないからです"
        self.assertEqual(list(engine.speech_parts(phrase, "en")), [phrase])
        text = "最初に確認してください、" + phrase
        self.assertEqual(list(engine.speech_parts(text, "en")), ["最初に確認してください、", phrase])

    def test_voice_limit_does_not_discard_following_sentences(self):
        jobs = Mock()
        sentence = "このプロジェクトについて確認したいことがあります。"
        jobs.get.side_effect = [(sentence * 2, np.ones(16000), "test", True, 0), StopIteration]
        with patch.object(engine, "load_voice"), patch.object(engine, "emit") as emit, \
             patch.object(engine, "live_voice", side_effect=[TimeoutError(), [np.array([123])]]), \
             patch.object(engine.logging, "exception"), self.assertRaises(StopIteration):
            engine.voice_worker(jobs, None, "en", "qwen", Mock())
        events = [call.kwargs for call in emit.call_args_list]
        self.assertEqual([e["event"] for e in events], ["generating", "warning", "voice", "generating"])
        self.assertIn("limit", events[1]["message"])
        self.assertEqual(events[2]["audio"], [123])
        self.assertFalse(events[-1]["active"])

    def test_continuous_timing_keeps_the_same_speaker_embedding(self):
        voice = QwenVoice.__new__(QwenVoice)
        voice.reference = None
        voice.speaker = Mock()
        voice.speaker.run.return_value = [np.ones(12)]
        voice.tokenizer = Mock()
        voice._codes = Mock(side_effect=lambda samples: len(samples))
        wav = np.sin(np.arange(72000, dtype=np.float32) * 0.05)
        voice.continuous = True
        quick = voice._reference(wav, "test")
        voice.continuous = False
        normal = voice._reference(wav, "test")
        self.assertIs(quick[0], normal[0])
        self.assertLess(quick[2], normal[2])
        self.assertEqual(normal[2], len(wav))
        voice.speaker.run.assert_called_once()

    def test_live_pacing_catches_up_without_changing_pitch_or_losing_the_tail(self):
        self.assertEqual(engine.playback_speed(0.5, False), 1)
        self.assertLess(engine.playback_speed(1.0, True), engine.playback_speed(3, True))
        self.assertEqual(engine.playback_speed(20, True), 1.3)
        t = np.arange(2 * engine.RATE) / engine.RATE
        tone = (12000 * np.sin(t * 2 * np.pi * 220)).astype(np.int16)
        blocks = np.array_split(tone, 5)
        self.assertIs(next(engine.paced_audio(blocks, 1)), blocks[0])
        output = list(engine.paced_audio(blocks, 1.25))
        self.assertGreater(len(output[0]), engine.RATE // 5)
        samples = np.concatenate(output)
        self.assertAlmostEqual(len(samples) / engine.RATE, 1.6, delta=0.04)
        peak = np.argmax(abs(np.fft.rfft(samples))) * engine.RATE / len(samples)
        self.assertAlmostEqual(peak, 220, delta=2)
        self.assertGreater(np.max(abs(samples[-400:])), 8000)

    def test_timeout_flushes_the_last_decoded_audio(self):
        tone = np.full(engine.RATE, 5000, dtype=np.int16)

        def interrupted():
            yield tone
            raise TimeoutError()

        blocks = []
        with self.assertRaises(TimeoutError):
            blocks.extend(engine.paced_audio(interrupted(), 1.2))
        expected = np.concatenate(list(engine.paced_audio([tone], 1.2)))
        np.testing.assert_array_equal(np.concatenate(blocks), expected)

    def test_stream_never_repeats_context_or_outputs_padding(self):
        voice = QwenVoice.__new__(QwenVoice)
        voice.steps = Mock(size=160)
        voice.wave = Mock()
        voice.wave.decode.side_effect = lambda block: np.repeat(block[0, :, 0], 1920)
        voice._reference = Mock()
        voice._prompt = Mock(return_value=np.zeros((1, 10, 1024)))
        for size in (1, 11, 17, 25, 57, 64):
            with self.subTest(frames=size):
                voice.continuous = size == 64
                codes = [np.full(16, i, np.int64) for i in range(size)]
                voice._generate = Mock(return_value=iter(codes))
                chunks = list(voice.stream("en", "test", None, "test"))
                np.testing.assert_array_equal(np.concatenate(chunks), np.repeat(np.arange(size), 1920))
                if size > 25:
                    self.assertGreater(len(chunks), 1)
                    self.assertGreaterEqual(len(chunks[0]), (16 if voice.continuous else 11) * 1920)

    def test_screen_pronunciation_changes_only_the_japanese_speech_prompt(self):
        voice = QwenVoice.__new__(QwenVoice)
        voice._reference = Mock(return_value=None)
        voice._prompt = Mock(return_value=np.zeros((1, 1, 1024)))
        voice._generate = Mock(return_value=[np.zeros(16)])
        voice._decode = Mock(return_value=np.ones(1920, np.float32))
        for language, phrase, spoken in (
            ("en", "画面を共有してください。", "がめんを共有してください。"),
            ("en", "計画面での課題", "計画面での課題"),
            ("ja", "Please share your screen.", "Please share your screen."),
        ):
            voice.generate(language, phrase, None, "test")
            self.assertEqual(voice._prompt.call_args.args[1], spoken)

    def test_short_first_chunk_is_played_even_if_it_is_the_last(self):
        voice = Mock()
        short = np.ones(2400, np.float32) * 0.5
        for count in (1, 2):
            voice.stream.return_value = iter([short] * count)
            chunks = list(engine.live_voice(voice, "en", "test", short, "test"))
            self.assertEqual(len(chunks), 1)
            self.assertEqual(len(chunks[0]), 1600 * count)
            self.assertTrue(np.all(chunks[0] > 0))


if __name__ == "__main__":
    unittest.main()
