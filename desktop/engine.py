"""Local speech worker. stdin carries tagged live frames or one raw mic clip."""
import json
import logging
import os
import queue
import re
import sys
import threading
from collections import deque
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import ctranslate2
import numpy as np
import sentencepiece as spm
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model, get_speech_timestamps, VadOptions

RATE = 16000
PACKET = 1600  # 100 ms, mono, little-endian i16


def meeting_terms(text):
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


class Translator:
    def __init__(self, folder):
        self.source = spm.SentencePieceProcessor(model_file=str(folder / "src.spm.model"))
        self.target = spm.SentencePieceProcessor(model_file=str(folder / "tgt.spm.model"))
        self.model = ctranslate2.Translator(
            str(folder), device="cpu", compute_type="int8", intra_threads=4
        )

    def __call__(self, text):
        tokens = self.source.encode(text, out_type=str)
        result = self.model.translate_batch([tokens], beam_size=4, max_decoding_length=192)
        return self.target.decode(result[0].hypotheses[0]).strip()


def load_asr(folder):
    path = str(folder / "faster-whisper-small")
    cuda = Path(sys.prefix) / "Lib/site-packages/nvidia/cublas/bin"
    if (cuda / "cublas64_12.dll").is_file() and ctranslate2.get_cuda_device_count():
        try:
            os.environ["PATH"] = str(cuda) + os.pathsep + os.environ.get("PATH", "")
            with os.add_dll_directory(str(cuda)):
                model = WhisperModel(path, device="cuda", compute_type="float16",
                                     local_files_only=True)
                # Trigger library loading before opening the microphone.
                model.encode(np.zeros((80, 3000), dtype=np.float32))
                return model
        except (RuntimeError, OSError, ValueError):
            logging.warning("GPU initialization failed, switching to CPU")
    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=6,
                        local_files_only=True)


class Pipeline:
    def __init__(self, folder, languages=("en", "ja")):
        self.asr = load_asr(folder)
        models = {"en": "quickmt-en-ja", "ja": "quickmt-ja-en"}
        self.translate = {lang: Translator(folder / models[lang]) for lang in languages}

    def recognize_and_translate(self, audio, language):
        text = self.transcribe(audio, language)
        if not text:
            return "", ""
        source = meeting_terms(text) if language == "en" else text
        return text, self.translate[language](source)

    def transcribe(self, audio, language):
        segments, _ = self.asr.transcribe(
            audio, language=language, task="transcribe", temperature=0,
            beam_size=3, condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False, suppress_blank=True,
        )
        return "".join(s.text for s in segments if s.avg_logprob > -1.1).strip()


class Segmenter:
    """Independent recurrent Silero state for one speaker. A pause commits a phrase."""
    def __init__(self):
        self.vad = get_vad_model().session
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = self.h.copy()
        self.tail = np.zeros(64, dtype=np.float32)
        self.lead = deque(maxlen=8)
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
            speech = score >= (0.32 if self.frames else 0.54)
            if not self.frames:
                if not speech:
                    self.lead.append(frame)
                    continue
                self.frames.extend(self.lead)
                self.lead.clear()
            self.frames.append(frame)
            self.voiced += int(speech)
            self.quiet = 0 if speech else self.quiet + 1
            # Prefer a breath over a mid-word cut. Bound continuous speech to 8 s.
            if self.quiet >= 14 or (len(self.frames) >= 135 and self.quiet >= 5) or len(self.frames) >= 250:
                if self.voiced >= 5:
                    yield np.concatenate(self.frames)
                self.frames.clear()
                self.quiet = self.voiced = 0


def emit(**fields):
    print(json.dumps(fields, ensure_ascii=True), flush=True)


def capture(segments, pending):
    try:
        while True:
            packet = sys.stdin.buffer.read(1 + PACKET * 2)
            if not packet:
                break
            if len(packet) != 1 + PACKET * 2 or packet[0] > 1:
                raise ValueError("Invalid audio packet")
            source = packet[0]
            pcm = np.frombuffer(packet, dtype="<i2", offset=1).astype(np.float32) / 32768
            for audio in segments[source].feed(pcm):
                pending.put_nowait((source, audio))
    except queue.Full:
        pending.put("Speech processing fell behind. Restart subtitles.")
    except Exception:
        pending.put("Unable to read the audio stream.")
    finally:
        pending.put(None)


def main(folder, language):
    pipeline = Pipeline(folder)
    languages = [language, "ja" if language == "en" else "en"]
    segments = [Segmenter(), Segmenter()]
    pending = queue.Queue(maxsize=5)
    emit(event="ready", device=pipeline.asr.model.device)
    threading.Thread(target=capture, args=(segments, pending), daemon=True).start()
    while (item := pending.get()) is not None:
        if isinstance(item, str):
            emit(event="error", message=item)
            return
        source, audio = item
        lang = languages[source]
        text, translation = pipeline.recognize_and_translate(audio, lang)
        if translation:
            emit(event="caption", source=source, text=text, translation=translation)


def japanese_voice(text):
    import av
    import pyopenjtalk

    samples, rate = pyopenjtalk.tts(text)
    mono = np.clip(samples, -32768, 32767).astype(np.int16)
    frame = av.AudioFrame.from_ndarray(mono[None, :], format="s16", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
    frames = resampler.resample(frame) + resampler.resample(None)
    return np.concatenate([f.to_ndarray().ravel() for f in frames])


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
    return np.frombuffer(bytes(stream.GetData()), dtype="<i2")


def replay(folder, language):
    emit(event="ready")
    clip = np.frombuffer(sys.stdin.buffer.read(), dtype="<i2").astype(np.float32) / 32768
    spans = get_speech_timestamps(clip, VadOptions(min_speech_duration_ms=150))
    if not spans:
        emit(event="error", message="No speech detected. Try a short sentence during the countdown.")
        return
    pipeline = Pipeline(folder, [language])
    audio = clip[spans[0]["start"]:spans[-1]["end"]]
    text, translation = pipeline.recognize_and_translate(audio, language)
    if not translation:
        emit(event="error", message="Could not translate the clip. Check ‘I speak’ and try again.")
        return
    try:
        samples = japanese_voice(translation) if language == "en" else english_voice(translation)
        if not samples.size or not samples.any() or samples.size > RATE * 30:
            raise ValueError("Invalid replay audio")
    except Exception:
        fix = ("Run setup_speech.py to install the Japanese voice." if language == "en"
               else "Check the English desktop voice in Windows and run setup_speech.py.")
        emit(event="error", message=f"Speech playback failed. {fix}")
        return
    emit(event="replay", text=text, translation=translation, audio=samples.tolist())


if __name__ == "__main__":
    try:
        run = replay if sys.argv[3:] == ["replay"] else main
        run(Path(sys.argv[1]), sys.argv[2])
    except Exception as exc:
        emit(event="error", message=f"Local model error ({type(exc).__name__}). Check the speech files.")
        raise
