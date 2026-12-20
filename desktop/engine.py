"""Local speech worker. stdin carries tagged live frames or one raw mic clip."""
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import NamedTuple

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# A separate GPU runtime keeps OpenVoice and captions on their existing installation.
if __name__ == "__main__" and sys.argv[4:5] == ["qwen"]:
    gpu = Path(sys.prefix).parent / "qwen-cuda"
    if (gpu / "onnxruntime").is_dir():
        sys.path.insert(0, str(gpu))
        dirs = [Path(sys.prefix) / "Lib/site-packages/nvidia/cublas/bin",
                *(gpu / "nvidia").glob("*/bin")]
        os.environ["PATH"] = os.pathsep.join(map(str, dirs)) + os.pathsep + os.environ.get("PATH", "")

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model, get_speech_timestamps, VadOptions

RATE = 16000
PACKET = 640  # 40 ms, mono, little-endian i16


def meeting_terms(text):
    # In a call, "on your side" in a question about reception means at
    # the other endpoint. Keep literal uses such as "I'm on your side".
    text = re.sub(r"\b(how(?:'s| is) (?:it|the (?:sound|audio|video|connection))) on your (?:side|end)\b",
                  r"\1 over there", text, flags=re.IGNORECASE)
    # The model sometimes reverses "unmute" in polite requests. Expand the
    # English verb for translation only, preserving the original transcript.
    def expand(match):
        owner = match.group(1) or ("my" if match.group(0).lower().endswith("myself") else "your")
        verb = "Take" if match.group(0)[0].isupper() else "take"
        return f"{verb} {owner} microphone off mute"

    return re.sub(
        r"\bunmute\s+(?:(?:(your|my|the)\s+)?mic(?:rophone)?|yourself|myself)\b",
        expand, text, flags=re.IGNORECASE,
    )


if "Translator" not in globals():
    import runpy
    Translator = runpy.run_path(str(Path(__file__).with_name("quickmt.py")))["Translator"]
    LambdaTranslation = runpy.run_path(str(Path(__file__).with_name("aws_client.py")))["LambdaTranslation"]


def load_asr(folder, share_gpu=False):
    path = str(folder / "faster-whisper-small")
    cuda = Path(sys.prefix) / "Lib/site-packages/nvidia/cublas/bin"
    if (cuda / "cublas64_12.dll").is_file() and ctranslate2.get_cuda_device_count():
        try:
            os.environ["PATH"] = str(cuda) + os.pathsep + os.environ.get("PATH", "")
            with os.add_dll_directory(str(cuda)):
                # Leave headroom for Qwen's streaming decoder on small GPUs.
                precision = "float16"
                if share_gpu and "int8_float16" in ctranslate2.get_supported_compute_types("cuda"):
                    precision = "int8_float16"
                model = WhisperModel(path, device="cuda", compute_type=precision,
                                     local_files_only=True)
                # Trigger library loading before opening the microphone.
                model.encode(np.zeros((80, 3000), dtype=np.float32))
                return model
        except (RuntimeError, OSError, ValueError):
            logging.warning("GPU initialization failed, switching to CPU")
    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=6,
                        local_files_only=True)


class Word(NamedTuple):
    word: str
    start: float
    end: float


def english_words(tokens, starts, durations, length):
    """Merge subwords and punctuation before finding a safe audio boundary."""
    words = []
    for i, (token, start) in enumerate(zip(tokens, starts, strict=True)):
        if not token:
            continue
        span = durations[i] if i < len(durations) else 0.08
        end = min(length, start + max(0.08, span))
        if words and not token[0].isspace():
            last = words[-1]
            words[-1] = Word(last.word + token, last.start, max(last.end, end))
        else:
            words.append(Word(token, start, end))
    return words


class EnglishRecognizer:
    def __init__(self, folder):
        source = globals().get("PARAKEET_WORKER")
        if source is None:
            source = Path(__file__).with_name("parakeet_worker.py").read_text(encoding="utf8")
        self.child = subprocess.Popen(
            [sys.executable, "-I", "-B", "-u", "-c", source, str(folder.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if self.child.stdout.readline().strip() != b"ready":
            self.close()
            raise RuntimeError("English recognition startup failed")

    def decode(self, audio):
        data = np.asarray(audio, dtype="<f4").tobytes()
        self.child.stdin.write(len(data).to_bytes(4, "little") + data)
        self.child.stdin.flush()
        text, tokens, starts, spans = json.loads(self.child.stdout.readline())
        return text.strip(), english_words(tokens, starts, spans, len(audio) / RATE)

    def close(self):
        self.child.terminate()
        self.child.wait()
        self.child.stdin.close()
        self.child.stdout.close()


class Pipeline:
    def __init__(self, folder, languages=("en", "ja"), share_gpu=False, english=False):
        self.folder = folder
        self.share_gpu = share_gpu
        self.english = None
        if english and (folder / "parakeet-runtime").is_dir():
            try:
                self.english = EnglishRecognizer(folder)
            except (OSError, RuntimeError):
                logging.warning("Using Whisper for English")
        self.asr = None if self.english else load_asr(folder, share_gpu)
        models = {"en": "quickmt-en-ja", "ja": "quickmt-ja-en"}
        self.translate = {lang: Translator(folder / models[lang]) for lang in languages}

    def decode_english(self, audio):
        if self.english is not None:
            try:
                return self.english.decode(audio)
            except (OSError, ValueError, RuntimeError):
                self.english.close()
                self.english = None
                logging.warning("English worker unavailable, retrying with Whisper")
        return None

    def whisper(self):
        if self.asr is None:
            self.asr = load_asr(self.folder, self.share_gpu)
        return self.asr

    def recognize_and_translate(self, audio, language):
        text = self.transcribe(audio, language)
        if not text:
            return "", ""
        source = meeting_terms(text) if language == "en" else text
        return text, self.translate[language](source)

    def transcribe(self, audio, language):
        if language == "en" and (result := self.decode_english(audio)) is not None:
            return result[0]
        segments, _ = self.whisper().transcribe(
            audio, language=language, task="transcribe", temperature=0,
            beam_size=3, condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False, suppress_blank=True,
        )
        return "".join(s.text for s in segments if s.avg_logprob > -1.1).strip()

    def timed_words(self, audio, language):
        if language == "en" and (result := self.decode_english(audio)) is not None:
            return result[1]
        segments, _ = self.whisper().transcribe(
            audio, language=language, task="transcribe", temperature=0,
            beam_size=3, condition_on_previous_text=False, word_timestamps=True,
            vad_filter=False, suppress_blank=True,
        )
        return [word for segment in segments if segment.avg_logprob > -1.1
                for word in segment.words or []]


def next_word(words, boundary, previous):
    """Skip previously published words in the overlap, allowing for timing drift."""
    if not boundary:
        return 0
    def key(word):
        return re.sub(r"[^\w]", "", word.casefold())
    old = [key(w) for w in previous]
    hits = []
    for i, word in enumerate(words):
        delta = abs(word.end - boundary)
        if delta > 0.36:
            continue
        match = 0
        for a, b in zip(reversed(old), reversed(words[:i + 1])):
            if not a or a != key(b.word):
                break
            match += 1
        # A single matching word beginning at the boundary can be the
        # speaker repeating it, even when Whisper merged the older words.
        if match and (match > 1 or word.start < boundary):
            hits.append((match, -delta, i + 1))
    if hits:
        return max(hits)[2]
    return next((i for i, w in enumerate(words)
                 if w.end > boundary + 0.12 or (w.start + w.end) / 2 > boundary), len(words))


_japanese = threading.local()


def japanese_breaks(text):
    # Whisper's timestamps can be per character for Japanese. Intersect those
    # positions with actual dictionary tokens, keeping words such as 少し intact.
    if not hasattr(_japanese, "tokenizer"):
        from sudachipy import dictionary
        _japanese.tokenizer = dictionary.Dictionary().tokenizer()
    return {token.end(): token.part_of_speech()[0]
            for token in _japanese.tokenizer.tokenize(text)}


def clause_end(words, start, duration, language):
    """Retain unfinished words and use following speech to choose a clause boundary."""
    choices = []
    # A series of early commas must not cause unbounded growth of the
    # uncommitted suffix. Prefer a later boundary when we already have context.
    earliest = max(start + 1.15, duration - 4.5)
    sentence = "".join(w.word for w in words)
    boundaries = japanese_breaks(sentence) if language == "ja" else {}
    offset = 0
    for i in range(1, len(words)):
        left, right = words[i - 1], words[i]
        offset += len(left.word)
        if left.end < earliest or left.end > duration - 0.32:
            continue
        if language == "en" and not right.word.startswith(" "):
            continue
        if language == "ja" and (offset not in boundaries or right.word.startswith(("。", "、", "！", "？"))):
            continue
        punctuation = left.word.rstrip().endswith((".", "!", "?", "。", "？", "！"))
        comma = left.word.rstrip().endswith((",", ";", "、", "，"))
        following = right.word.strip().lower()
        restart = language == "en" and following in {
            "and", "but", "then", "now", "because", "so", "please", "we", "i", "they", "you"
        }
        gap = min(0.35, max(0, right.start - left.end))
        # Parakeet token times are quantized in 80 ms steps. A one- or
        # two-frame gap inside a noun phrase is not a speaker pause.
        if isinstance(left, Word) and gap < 0.20:
            gap = 0
        score = 5 * punctuation + 2 * comma + 1.3 * restart + 5 * gap
        if language == "en" and following in {"and", "but", "because"}:
            score += 1.2
        if language == "en" and left.word.strip().lower() in {
            "a", "an", "the", "to", "of", "for", "with", "in", "on", "about",
            "what", "when", "who", "where", "how", "which", "why", "because",
            "if", "that", "whether", "and", "or", "but", "can", "will", "should",
            "i", "we", "they", "you", "he", "she", "it", "everyone", "be", "might",
        }:
            # "what we did" and "because I ..." need the following subject.
            # Only consider this split as a last resort in a long window.
            if duration - start < 5.8:
                continue
            score -= 4
        if language == "ja":
            if sentence[:offset].rstrip().endswith(("ます", "です", "ました", "ません", "でした",
                                                  "ください", "ましょう", "ますか", "ですか")):
                score += 3.5
            elif boundaries[offset] == "助詞" and duration - start >= 5.8:
                score += 1
        if score or duration - start >= 5.8:
            choices.append((score - abs(left.end - start - 3.4) * 0.6, i))
    return max(choices)[1] if choices else 0


def live_result(pipeline, language, phrase, context, preview=None):
    """Only preview ongoing speech. Pause candidates stay private until confirmed."""
    if not phrase.more and context is None:
        text, translation = pipeline.recognize_and_translate(phrase.audio, language)
        return (text, translation, phrase.audio, text), None
    audio = phrase.audio
    boundary, previous = 0, []
    if context is not None:
        tail, boundary, previous = context
        audio = np.concatenate((tail, audio))
    duration = len(audio) / RATE
    words = pipeline.timed_words(audio, language)
    words = words[next_word(words, boundary, previous):]
    cut = clause_end(words, boundary, duration, language) if phrase.more else len(words)
    carry = None
    if phrase.more:
        if not cut:
            if duration < 9:
                if preview and len(words) > 1:
                    # Show what we have locally while waiting for a clause.
                    # Keep the unstable last word and full audio for the next pass.
                    preview("".join(w.word for w in words[:-1]).strip())
                return None, (audio, boundary, previous)
            # Never finalize a partial last word just to bound the window.
            # Retry recent speech if recognition was empty or timestamps stale.
            carry = (audio[-6 * RATE:].copy(), 0, [])
            cut = sum(w.end <= duration - 6 for w in words)
        if cut and words[cut-1].end > boundary and words[cut-1].end >= duration - 6:
            end = min(duration, float(words[cut-1].end))
            begin = max(0, round((end - 1.6) * RATE))
            carry = (audio[begin:].copy(), end - begin / RATE, [w.word for w in words[max(0, cut-8):cut]])
    if not cut:
        return None, carry
    committed = words[:cut]
    text = "".join(w.word for w in committed).strip()
    if not text:
        return None, carry
    source = meeting_terms(text) if language == "en" else text
    translation = pipeline.translate[language](source)
    # Match reference words and sound, without feeding a whole monologue into Qwen.
    reference = [w for w in committed if w.end <= boundary + 3.8] or committed[:1]
    stop = min(len(audio), round((reference[-1].end + 0.04) * RATE))
    start = max(0, round((boundary - 0.04) * RATE))
    clip = audio[start:stop]
    return (text, translation, clip, "".join(w.word for w in reference).strip()), carry


class Phrase:
    """Recognition may run during a pause. Publish only after it is confirmed."""
    def __init__(self, frames, more=False):
        self.more = more
        self.captured = time.monotonic()
        self.audio = np.concatenate(frames)
        self.decided = threading.Event()
        self.cancelled = False

    def decide(self, cancelled=False):
        self.cancelled = cancelled
        self.decided.set()


class Segmenter:
    """Independent recurrent Silero state for one speaker. A pause commits a phrase."""
    def __init__(self, early=False, fast_english=False):
        self.early = early
        self.fast_english = fast_english
        self.continuing = False
        self.candidate = None
        self.vad = get_vad_model().session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = self.h.copy()
        self.tail = np.zeros(64, dtype=np.float32)
        self.lead = deque(maxlen=12)
        self.idle = 0
        self.frames = []
        self.quiet = 0
        self.voiced = 0

    def feed(self, packet):
        # The exported network consumes 512 samples plus 64 context samples.
        data = np.concatenate((self.tail, packet))
        count = (len(data) - 64) // 512
        context = np.stack([data[i*512:i*512+576] for i in range(count)])
        self.tail = data[count*512:].copy()
        scores, self.h, self.c = self.vad.run(
            None, {"input": context, "h": self.h, "c": self.c}
        )
        for block, score in zip(context, scores.reshape(-1)):
            frame = block[64:]
            speech = score >= (0.28 if self.frames or self.continuing else 0.46)
            if not self.frames and not self.continuing:
                if not speech:
                    self.lead.append(frame)
                    self.idle += 1
                    # After loud speech Silero can suppress a quiet next
                    # turn. Forget its recurrent state during long silence,
                    # keeping the actual pre-roll and partial input frame.
                    if self.idle >= 16:
                        self.h.fill(0)
                        self.c.fill(0)
                        self.idle = 0
                    continue
                self.idle = 0
                self.frames.extend(self.lead)
                self.lead.clear()
            self.frames.append(frame)
            self.voiced += int(speech)
            self.quiet = 0 if speech else self.quiet + 1
            if speech and self.candidate is not None:
                # The speaker continued. Keep all frames for the longer phrase.
                self.candidate.decide(cancelled=True)
                self.candidate = None
            if self.early and self.quiet == 3 and (self.voiced >= 5 or self.continuing):
                self.candidate = Phrase(self.frames)
                yield self.candidate
            # Transport boundaries are not transcription boundaries. Always
            # flush the final tail, even if only one word followed a window.
            paused = self.quiet >= 10
            # Look for the first complete clause sooner. Later passes keep
            # their larger stride to leave GPU time for voice generation.
            stride = 112 if self.continuing else 80  # 32 ms per VAD frame
            if self.fast_english:
                # CPU recognition can check for a clause more frequently
                # without taking the GPU away from voice generation.
                stride = 80
            if paused or (len(self.frames) >= stride and speech):
                if self.candidate is not None:
                    self.candidate.decide()
                    self.candidate = None
                elif self.voiced >= 5 or self.continuing:
                    phrase = Phrase(self.frames, more=not paused)
                    phrase.decide()
                    yield phrase
                self.continuing = not paused
                if paused:
                    self.h.fill(0)
                    self.c.fill(0)
                self.frames.clear()
                self.quiet = self.voiced = 0


output_lock = threading.Lock()


def emit(**fields):
    line = json.dumps(fields, ensure_ascii=True)
    with output_lock:
        print(line, flush=True)


def capture(segments, pending):
    error = None
    try:
        while True:
            packet = sys.stdin.buffer.read(1 + PACKET * 2)
            if not packet:
                break
            if len(packet) != 1 + PACKET * 2 or packet[0] > 1:
                raise ValueError("Invalid audio packet")
            source = packet[0]
            pcm = np.frombuffer(packet, dtype="<i2", offset=1).astype(np.float32) / 32768
            for phrase in segments[source].feed(pcm):
                pending.put_nowait((source, phrase))
    except queue.Full:
        error = "Speech processing fell behind. Restart subtitles."
    except Exception:
        error = "Unable to read the audio stream."
    finally:
        # Resolve speculative work even if the input pipe closes mid-pause.
        for segment in segments:
            if segment.candidate is not None:
                segment.candidate.decide(cancelled=True)
        if error:
            pending.put(error)
        pending.put(None)


SAM_ERROR = "Local AWS SAM unavailable. Start Relay SAM on port 3001 and check Docker and the SDK."


def recognized_phrases(pipeline, languages, pending):
    contexts = [None, None]
    while (item := pending.get()) is not None:
        if isinstance(item, str):
            emit(event="error", message=item)
            return
        source, phrase = item
        if phrase.cancelled:
            continue
        # Publish drafts through the same FIFO as translations, so a slow
        # SAM response cannot overwrite a later draft.
        draft = []
        result, carry = live_result(pipeline, languages[source], phrase, contexts[source], draft.append)
        # A late Bluetooth packet can delay confirmation. Capture resolves
        # the decision on resumed speech, confirmed silence or disconnection.
        phrase.decided.wait()
        if phrase.cancelled:
            continue
        continuous = phrase.more or contexts[source] is not None
        contexts[source] = carry
        if result is not None:
            yield source, phrase.captured, continuous, result
        elif draft and draft[0]:
            yield source, phrase.captured, continuous, (draft[0] + "…", None, None, None)


def prefetch_phrases(phrases):
    """Let Whisper handle the next turn while SAM translates, in capture order."""
    ready = queue.Queue(maxsize=2)

    def recognize():
        try:
            for phrase in phrases:
                ready.put(phrase)
        except Exception as exc:
            ready.put(exc)
        finally:
            ready.put(None)

    threading.Thread(target=recognize, daemon=True).start()
    while (item := ready.get()) is not None:
        if isinstance(item, Exception):
            raise item
        yield item


def main(folder, language, speak=True, model="openvoice", backend="local"):
    remote = None
    sam = backend == "sam"
    if backend in ("aws", "sam"):
        try:
            remote = LambdaTranslation.connect(sam=sam)
            # Initialize both models before opening the microphone.
            remote("en", "Hello")
            remote("ja", "こんにちは")
        except Exception:
            emit(event="error", message=SAM_ERROR if sam else
                 "AWS translation unavailable. Check the SDK, sign-in, region and Lambda deployment.")
            return
    pipeline = Pipeline(folder, () if remote else ("en", "ja"),
                        share_gpu=speak and model == "qwen", english=language == "en")
    if remote:
        # Keep speculative recognition local until the pause is confirmed.
        pipeline.translate = {"en": str, "ja": str}
    languages = [language, "ja" if language == "en" else "en"]
    device = "parakeet" if pipeline.english else pipeline.asr.model.device
    segments = [Segmenter(early=device != "cpu", fast_english=bool(pipeline.english and lang == "en"))
                for lang in languages]
    pending = queue.Queue(maxsize=12)
    voices = queue.Queue(maxsize=10) if speak else None
    voice_thread = None
    if speak:
        warmed = threading.Event()
        voice_thread = threading.Thread(target=voice_worker, args=(voices, folder, language, model, warmed),
                                        daemon=True)
        voice_thread.start()
        warmed.wait()
    # Initialize speech decoding and translations before accepting live input.
    pipeline.transcribe(np.zeros(RATE, np.float32), language)
    pipeline.translate[language]("こんにちは" if language == "ja" else "Hello")
    emit(event="ready", device=device, packet=PACKET)
    if voice_thread and not voice_thread.is_alive():
        emit(event="warning", message="Voice unavailable. Run setup_speech.py or switch models.")
    threading.Thread(target=capture, args=(segments, pending), daemon=True).start()
    phrases = recognized_phrases(pipeline, languages, pending)
    if remote:
        phrases = prefetch_phrases(phrases)
    for source, captured, continuous, result in phrases:
        text, translation, audio, reference_text = result
        if translation is None:
            emit(event="recognized", source=source, text=text)
            continue
        if translation and remote is not None:
            # The finalized source is already available while SAM runs.
            emit(event="recognized", source=source, text=text)
            try:
                translation = remote(languages[source], translation)
            except Exception:
                emit(event="error", message=SAM_ERROR if sam else
                     "AWS translation interrupted. Check your connection or choose local translation.")
                return
        if translation:
            emit(event="caption", source=source, text=text, translation=translation)
            # Only the wearer's mic can drive outgoing speech or update their voice.
            if source == 0 and voice_thread is not None and voice_thread.is_alive():
                try:
                    voices.put_nowait((translation, audio, reference_text, continuous, captured))
                except queue.Full:
                    emit(event="warning", message="Speech queue full. One phrase is available in captions only.")


def resample(samples, rate, target):
    import av

    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[None], dtype=np.float32),
                                       format="flt", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target)
    frames = resampler.resample(frame) + resampler.resample(None)
    return np.concatenate([f.to_ndarray().ravel() for f in frames])


def japanese_voice(text):
    import pyopenjtalk

    samples, rate = pyopenjtalk.tts(text)
    return resample(samples / 32768, rate, 22050)


def english_voice(text):
    from win32com.client import Dispatch

    voice = Dispatch("SAPI.SpVoice")
    voices = voice.GetVoices()
    for index in range(voices.Count):
        token = voices.Item(index)
        # The primary language ID is the low 10 bits of the Windows LANGID.
        if int(token.GetAttribute("Language").split(";")[0], 16) & 0x3ff == 9:
            voice.Voice = token
            break
    else:
        raise RuntimeError("Missing English voice")
    stream = Dispatch("SAPI.SpMemoryStream")
    stream.Format.Type = 18  # SAFT16kHz16BitMono
    voice.AllowAudioOutputFormatChangesOnNextSet = False
    voice.AudioOutputStream = stream
    voice.Speak(text, 16)  # SVSFIsNotXML, always treat translated text as plain text
    samples = np.frombuffer(bytes(stream.GetData()), dtype="<i2")
    return resample(samples.astype(np.float32) / 32768, RATE, 22050)


class VoiceMatch:
    """Session-only OpenVoice V2 matching. Never persist a voice or take a file reference."""
    def __init__(self, folder):
        import onnxruntime as ort

        models = folder / "OpenVoiceV2-ONNX" / "fp16"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3

        def load(name):
            return ort.InferenceSession(str(models / name), options,
                                        providers=["CPUExecutionProvider"])

        self.encoder = load("ref_encoder.onnx")
        self.converter = load("converter.onnx")
        self.references = deque(maxlen=4)
        self.window = np.hanning(1025)[:-1].astype(np.float32)
        self.rng = np.random.default_rng(0)

    def features(self, audio):
        padded = np.pad(audio, 384, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, 1024)[::256]
        power = np.abs(np.fft.rfft(frames * self.window)) ** 2
        return np.sqrt(power + 1e-6).astype(np.float32)[None]

    def embedding(self, features):
        return self.encoder.run(None, {"spec": features})[0][:, :, None]

    def speak(self, language, text, mic):
        # Average recent mic phrases so a short word cannot replace a good reference.
        if not self.references or len(mic) >= RATE:
            ref = resample(mic, RATE, 22050)
            ref *= min(20.0, 0.85 / max(float(np.abs(ref).max()), 1e-5))
            self.references.append((self.embedding(self.features(ref)), min(len(mic), RATE * 5)))
        embeddings, weights = zip(*self.references)
        target = np.average(embeddings, axis=0, weights=weights).astype(np.float32)
        base = japanese_voice(text) if language == "en" else english_voice(text)
        if not 0 < base.size <= 22050 * 30:
            raise ValueError("Invalid speech duration")
        features = self.features(base)
        generated = self.converter.run(None, {
            "spec": features.transpose(0, 2, 1).copy(),
            "src_se": self.embedding(features),
            "tgt_se": target,
            "noise": self.rng.standard_normal((1, 192, features.shape[1]), dtype=np.float32),
        })[0]
        audio = resample(generated.ravel(), 22050, RATE)
        peak = np.abs(audio).max()
        if not np.isfinite(peak) or peak < 1e-5:
            raise ValueError("Invalid voice output")
        return (audio * (19000 / peak)).astype(np.int16)


def load_voice(folder, language, model):
    if model == "qwen":
        # Windows embeds the speech modules in its executable.
        if "QwenVoice" in globals():
            return QwenVoice(folder)
        import runpy
        module = runpy.run_path(str(Path(__file__).with_name("qwen_voice.py")))
        return module["QwenVoice"](folder)
    if language == "ja":
        import pythoncom
        pythoncom.CoInitialize()
    return VoiceMatch(folder)


def synthesize(voice, model, language, translation, audio, text):
    if model != "qwen":
        return voice.speak(language, translation, audio)
    wav = resample(audio, RATE, 24000)
    wav *= min(15.0, 0.8 / max(float(np.abs(wav).max()), 1e-5))
    speech = voice.generate(language, translation, wav, text)
    output = resample(speech, 24000, RATE)
    peak = np.abs(output).max()
    if not np.isfinite(peak) or peak < 1e-5:
        raise ValueError("Invalid Qwen audio")
    # Some prompts introduce a long pause before the first word. Keep a small
    # margin around speech so quiet initial consonants and endings survive.
    voiced = np.flatnonzero(np.abs(output) >= peak * 0.01)
    start = max(0, voiced[0] - RATE // 10)
    end = voiced[-1] + RATE // 6
    return (output[start:end] * (19000 / peak)).astype(np.int16)


def live_voice(voice, language, translation, audio, text):
    wav = resample(audio, RATE, 24000)
    wav *= min(15.0, 0.8 / max(float(np.abs(wav).max()), 1e-5))
    started = False
    buffered = None
    sent_audio = False
    for chunk in voice.stream(language, translation, wav, text):
        output = resample(chunk, 24000, RATE)
        if not np.isfinite(output).all():
            raise ValueError("Invalid voice samples")
        if not started:
            voiced = np.flatnonzero(np.abs(output) > 0.005)
            if not voiced.size:
                continue
            output = output[max(0, voiced[0] - RATE // 25):]
            started = True
        # One gain across all chunks avoids jumps in the middle of a word.
        samples = (np.clip(output, -1, 1) * 24500).astype(np.int16)
        if buffered is not None:
            samples = np.concatenate([buffered, samples])
            buffered = None
        elif not sent_audio and len(samples) < int(0.37 * RATE):
            # Trimming a long initial pause can leave too little time to decode
            # the next chunk. Hold only that short prefix for one more chunk.
            buffered = samples
            continue
        yield samples
        sent_audio = True
    if buffered is not None:
        yield buffered
    if not started:
        raise ValueError("Silent Qwen output")


def speech_parts(text, language):
    """Bound individual voice prompts without changing the full caption."""
    limit = 38 if language == "en" else 105  # target Japanese / English
    text = text.strip()
    while len(text) > limit:
        window = text[:limit]
        end = max((m.end() for m in re.finditer(r"[。！？!?]|\.(?=\s)", window)), default=0)
        if not end and language == "en":
            # Keep an unbroken clause together if it only slightly exceeds
            # the target. A second prompt can leave a gap mid-sentence.
            end = max((m.end() for m in re.finditer(r"[、，,;；]", window)), default=0)
            if not end and len(text) <= 46:
                break
        if not end:
            end = max((m.end() for m in re.finditer(r"[、，,;；]|\s", window)), default=0)
        if not end:
            if language == "en":
                breaks = japanese_breaks(text)
                choices = [i for i in breaks if i <= limit]
                end = max(choices, key=lambda i: (i >= limit // 2 and breaks[i] == "助詞", i),
                          default=limit)
            else:
                end = limit
        yield text[:end].strip()
        text = text[end:].lstrip()
    if text:
        yield text


def playback_speed(age, continuous):
    # Include recognition, translation and any already scheduled playback.
    # Keep short turns at normal speed and ease off as the queue drains.
    return 1 + min(0.30, max(0.08 if continuous else 0, (age - 1.2) * 0.14))


def paced_audio(chunks, speed):
    """Keep one pitch-preserving tempo filter across a whole spoken part."""
    if speed == 1:
        yield from chunks
        return
    import av

    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=RATE, format="s16", layout="mono")
    graph.link_nodes(source, graph.add("atempo", str(speed)), graph.add("abuffersink"))
    graph.configure()

    def drain():
        while True:
            try:
                yield graph.pull().to_ndarray().ravel()
            except (av.error.BlockingIOError, av.error.EOFError):
                return

    def finish():
        graph.push(None)
        tail = list(drain())
        if tail:
            yield np.concatenate(tail)

    first = True
    try:
        for samples in chunks:
            if first and len(samples) < RATE // 10:
                # A very short utterance can fit inside the filter latency.
                yield samples
                continue
            first = False
            # Small input frames let the filter emit most of each block
            # immediately. Batch them back together for the native player.
            ready = []
            for start in range(0, len(samples), 512):
                block = np.ascontiguousarray(samples[None, start:start + 512], dtype=np.int16)
                frame = av.AudioFrame.from_ndarray(block, format="s16", layout="mono")
                frame.sample_rate = RATE
                graph.push(frame)
                ready.extend(drain())
            if ready:
                yield np.concatenate(ready)
    except TimeoutError:
        yield from finish()
        raise
    yield from finish()


def voice_worker(jobs, folder, language, model, warmed):
    # Capture CUDA graphs here, on the same thread used for live inference.
    try:
        voice = load_voice(folder, language, model)
    except Exception:
        logging.exception("Loading voice model failed")
        return
    finally:
        warmed.set()
    playback_end = 0.0
    while True:
        translation, audio, text, continuous, captured = jobs.get()
        age = max(time.monotonic(), playback_end) - captured
        if model == "qwen":
            voice.continuous = continuous or age > 1.9
        try:
            emit(event="generating", active=True)
            parts = speech_parts(translation, language) if model == "qwen" else [translation]
            for part in parts:
                try:
                    if model == "qwen" and voice.steps and voice.wave:
                        chunks = live_voice(voice, language, part, audio, text)
                        for samples in paced_audio(chunks, playback_speed(age, continuous)):
                            # Bound the native playback queue without discarding
                            # middle chunks or blocking recognition.
                            ahead = playback_end - time.monotonic()
                            if ahead > 1.6:
                                time.sleep(ahead - 1.6)
                            emit(event="voice", audio=samples.tolist())
                            playback_end = max(playback_end, time.monotonic()) + len(samples) / RATE
                    else:
                        samples = synthesize(voice, model, language, part, audio, text)
                        emit(event="voice", audio=samples.tolist())
                except Exception as exc:
                    logging.exception("Voice inference error")
                    reason = ("Audio was cut short at the voice limit" if isinstance(exc, TimeoutError)
                              else "Voice generation failed")
                    emit(event="warning", message=reason + ". Continuing with the next phrase.")
        finally:
            emit(event="generating", active=False)


def replay(folder, language, model, sam=False):
    emit(event="ready")
    clip = np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype(np.float32) / 32768
    spans = get_speech_timestamps(clip, VadOptions(min_speech_duration_ms=150))
    if not spans:
        emit(event="error", message="No speech detected. Try a short sentence during the countdown.")
        return
    pipeline = Pipeline(folder, () if sam else [language], english=language == "en")
    audio = clip[spans[0]["start"]:spans[-1]["end"]]
    if sam:
        try:
            remote = LambdaTranslation.connect(sam=True)
            pipeline.translate[language] = lambda text: remote(language, text)
            text, translation = pipeline.recognize_and_translate(audio, language)
        except Exception:
            emit(event="error", message=SAM_ERROR)
            return
    else:
        text, translation = pipeline.recognize_and_translate(audio, language)
    # Release recognition and translation resources before voice synthesis.
    if pipeline.english:
        pipeline.english.close()
    del pipeline
    if not translation:
        emit(event="error", message="Could not translate the clip. Check ‘I speak’ and try again.")
        return
    try:
        voice = load_voice(folder, language, model)
        samples = synthesize(voice, model, language, translation, audio, text)
    except Exception as exc:
        emit(event="error", message=f"Voice matching failed ({type(exc).__name__}). Check memory and voice files.")
        return
    emit(event="replay", text=text, translation=translation, audio=samples.tolist())


if __name__ == "__main__":
    try:
        mode = sys.argv[3] if len(sys.argv) > 3 else "live"
        model = sys.argv[4] if len(sys.argv) > 4 else "openvoice"
        backend = sys.argv[5] if len(sys.argv) > 5 else "local"
        if mode == "replay":
            replay(Path(sys.argv[1]), sys.argv[2], model, backend == "sam")
        else:
            main(Path(sys.argv[1]), sys.argv[2], mode != "captions", model, backend)
    except Exception as exc:
        emit(event="error", message=f"Local model error ({type(exc).__name__}). Check the speech files.")
        raise
