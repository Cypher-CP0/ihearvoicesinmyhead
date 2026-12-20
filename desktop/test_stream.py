"""No microphone or downloaded weights required. Run with the speech environment."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

import engine
from qwen_voice import QwenVoice


class LiveTests(unittest.TestCase):
    def test_short_pause_cancels_early_result_without_losing_words(self):
        with patch.object(engine, "get_vad_model"):
            segment = engine.Segmenter(early=True)

        def feed(scores):
            segment.vad.run.return_value = np.array(scores), segment.h, segment.c
            return list(segment.feed(np.ones(len(scores) * 512, np.float32)))

        early, = feed([1] * 6 + [0] * 3)
        self.assertFalse(early.decided.is_set())
        final, = feed([1] * 6 + [0] * 7)
        self.assertTrue(early.decided.is_set() and early.cancelled)
        self.assertTrue(final.decided.is_set() and not final.cancelled)
        self.assertEqual(len(final.audio), 18 * 512)

    def test_stream_never_repeats_context_or_outputs_padding(self):
        voice = QwenVoice.__new__(QwenVoice)
        voice.steps = Mock(size=160)
        voice.wave = Mock()
        voice.wave.decode.side_effect = lambda block: np.repeat(block[0, :, 0], 1920)
        voice._reference = Mock()
        voice._prompt = Mock(return_value=np.zeros((1, 10, 1024)))
        for size in (1, 11, 17, 25, 57):
            with self.subTest(frames=size):
                codes = [np.full(16, i, np.int64) for i in range(size)]
                voice._generate = Mock(return_value=iter(codes))
                chunks = list(voice.stream("en", "test", None, "test"))
                np.testing.assert_array_equal(np.concatenate(chunks), np.repeat(np.arange(size), 1920))
                if size > 25:
                    self.assertGreater(len(chunks), 1)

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
