"""Local Qwen3-TTS Base voice prompting for the onnx-community CPU INT4 export."""

import json
import logging
import time
from pathlib import Path

import numpy as np


class CudaPredictor:
    """Reuse fixed device buffers for the 15 sequential residual groups per frame."""

    def __init__(self, path, ort):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), options, providers=[
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested",
                                       "enable_cuda_graph": "1"}),
            "CPUExecutionProvider",
        ])
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("GPU predictor unavailable")
        self.binding = self.session.io_binding()
        allocate = ort.OrtValue.ortvalue_from_shape_and_type
        self.hidden = allocate([1, 1024], np.float32, "cuda", 0)
        self.codes = allocate([1, 16], np.int64, "cuda", 0)
        self.prediction = allocate([1, 15, 2048], np.float32, "cuda", 0)
        self.binding.bind_ortvalue_input("talker_hidden", self.hidden)
        self.binding.bind_ortvalue_input("codec_ids", self.codes)
        self.binding.bind_ortvalue_output(self.session.get_outputs()[0].name, self.prediction)
        # Capture once on the same worker thread that will replay the graph.
        self.run(np.ones((1, 1024), np.float32), np.zeros((1, 16), np.int64))

    def run(self, hidden, codes):
        self.hidden.update_inplace(hidden)
        self.codes.update_inplace(codes)
        self.session.run_with_iobinding(self.binding)
        return self.prediction.numpy()


def paced_reference(wav, speed):
    import av

    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=24000, format="flt", layout="mono")
    graph.link_nodes(source, graph.add("atempo", str(speed)), graph.add("abuffersink"))
    graph.configure()
    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(wav[None]), format="flt", layout="mono")
    frame.sample_rate = 24000
    graph.push(frame)
    graph.push(None)
    result = []
    while True:
        try:
            result.append(graph.pull().to_ndarray().ravel())
        except av.error.EOFError:
            break
    return np.concatenate(result)


class QwenVoice:
    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

        root = folder / "Qwen3-TTS-12Hz-0.6B-Base"
        cfg = json.loads((root / "config.json").read_text())
        self.cfg = cfg["talker_config"]
        self.tokenizer = Tokenizer(models.BPE.from_file(
            str(root / "vocab.json"), str(root / "merges.txt")))
        self.tokenizer.normalizer = normalizers.NFC()
        split = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(split, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])

        def graph(name):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            options.log_severity_level = 3
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(str(root / "cpu_int4" / (name + ".onnx")),
                                        options, providers=["CPUExecutionProvider"])

        self.text = graph("text_embed")
        self.codec = graph("codec_embed")
        self.speaker = graph("speaker_encoder")
        self.encoder = graph("tok_encoder")
        self.talker = graph("talker_cache")
        gpu_predictor = root / "cuda_fp32/code_predictor.onnx"
        optimized = root / "stream-v1"
        self.steps = self.wave = self.prefill = None
        if (optimized / "predictor.onnx").is_file():
            gpu_predictor = optimized / "predictor.onnx"
        self.cuda = None
        self.graph = graph
        self.predictor = None
        if gpu_predictor.is_file() and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                self.cuda = CudaPredictor(gpu_predictor, ort)
            except Exception:
                logging.warning("Qwen GPU startup failed, using the CPU predictor")
        if self.cuda is None:
            self.predictor = graph("code_predictor")
        self.residual = graph("residual_embed")
        if self.cuda and (optimized / "step.onnx").is_file():
            try:
                if "CudaSteps" in globals():
                    steps, decoder, prefill = CudaSteps, CudaDecoder, cuda_prefill
                else:
                    import runpy
                    module = runpy.run_path(str(Path(__file__).with_name("live_cuda.py")))
                    steps, decoder = module["CudaSteps"], module["CudaDecoder"]
                    prefill = module["cuda_prefill"]
                self.steps = steps(optimized / "step.onnx", ort)
                self.wave = decoder(optimized / "decoder.onnx", ort)
            except Exception:
                logging.exception("Fast voice initialization failed, using standard decoding")
            if self.wave:
                try:
                    self.prefill = prefill(folder, ort)
                except Exception:
                    logging.warning("Using CPU for the voice prompt")
        self.decoder = None if self.wave else graph("tok_decoder")
        self.role = self._text([cfg["im_start_token_id"], cfg["assistant_token_id"],
                                self.tokenizer.token_to_id("Ċ")])
        self.bos, self.eos, self.pad = np.split(self._text([
            cfg["tts_bos_token_id"], cfg["tts_eos_token_id"], cfg["tts_pad_token_id"]
        ]), 3, axis=1)
        self.cache_names = [i.name for i in self.talker.get_inputs()[3:]]
        self.reference = None
        self.ref_length = 0
        self.continuous = False
        self.paced = None

    def _text(self, ids):
        return self.text.run(None, {"text_ids": np.array([ids], np.int64)})[0]

    def _codec(self, *ids):
        return self.codec.run(None, {"codec_ids": np.array([ids], np.int64)})[0]

    def _embed(self, codes):
        return self.residual.run(None, {"codec_ids": codes})[0][None]

    def _codes(self, wav):
        blocks = np.pad(wav, (0, -len(wav) % 24000)).reshape(-1, 1, 1, 24000)
        codes = np.concatenate([self.encoder.run(None, {"audio": b})[0][0] for b in blocks])
        # Each 1 s window rounds up to 13 frames. Drop the padded final frames.
        count = 13 * (len(blocks) - 1) + ((len(wav) - 1) % 24000) // 1920 + 1
        return self._embed(codes[:count])

    def _reference(self, wav, transcript):
        # Cache one prompt per session. Prefer a longer phrase to a short greeting.
        if self.reference is None or (self.ref_length < 72000 and len(wav) > self.ref_length):
            speaker = self.speaker.run(None, {"audio": wav[None]})[0].reshape(1, 1, -1)
            self.reference = speaker, self.tokenizer.encode(transcript).ids, wav
            self.ref_length = len(wav)
            self.paced = {}
        speaker, words, original = self.reference
        # For uninterrupted speech, shorten only the timing example. Speaker
        # identity is always encoded from the original, unmodified microphone.
        quick = self.continuous and len(original) >= 24000
        if quick not in self.paced:
            example = paced_reference(original, 1.30) if quick else original
            self.paced[quick] = self._codes(example)
        return speaker, words, self.paced[quick]

    def _prompt(self, lang, text, reference):
        speaker, words, speech = reference
        c = self.cfg
        tags = self._codec(c["codec_think_id"], c["codec_think_bos_id"],
                           c["codec_language_id"][lang], c["codec_think_eos_id"])
        # Align the text and audio channels of the non-streaming clone prompt.
        padding = self._codec(c["codec_pad_id"])
        return np.concatenate([
            self.role, tags + self.pad, speaker + self.pad, padding + self.bos,
            self._text(words + self.tokenizer.encode(text).ids) + padding,
            self.eos + padding, self._codec(c["codec_bos_id"]) + self.pad,
            speech + self.pad,
        ], axis=1)

    def _predict(self, hidden, codes, group):
        if self.cuda is not None:
            try:
                logits = self.cuda.run(hidden, codes)[0, group - 1]
                if np.isfinite(logits).all():
                    return logits
            except Exception:
                logging.warning("Qwen GPU inference failed, using the CPU predictor")
            self.cuda = None
            self.predictor = self.graph("code_predictor")
        prediction = self.predictor.run(None, {"talker_hidden": hidden, "codec_ids": codes})[0]
        return prediction[0, group - 1]

    def _generate(self, prompt, limit):
        rng = np.random.default_rng(42)

        def sample(logits):
            idx = np.argpartition(logits, -50)[-50:]
            scores = logits[idx].astype(np.float64)
            weights = np.exp((scores - scores.max()) / 0.8)
            return rng.choice(idx, p=weights / weights.sum())

        c = self.cfg
        stop = c["codec_eos_token_id"]
        empty = np.empty((1, c["num_key_value_heads"], 0, c["head_dim"]), np.float32)
        cache = dict.fromkeys(self.cache_names, empty)
        past = 0
        fast = self.steps if self.steps and prompt.shape[1] <= self.steps.size else None
        seen = set()
        for _ in range(limit):
            end = past + prompt.shape[1]
            if fast and past:
                logits, hidden = fast.run(prompt)
            else:
                inputs = {
                    "inputs_embeds": prompt,
                    "position_ids": np.tile(np.arange(past, end, dtype=np.int64), (3, 1, 1)),
                    "attention_mask": np.ones((1, end), np.int64),
                    **cache,
                }
                if fast and self.prefill:
                    try:
                        logits, hidden, *state = self.prefill.run(None, inputs)
                    except Exception:
                        self.prefill = None
                        logits, hidden, *state = self.talker.run(None, inputs)
                else:
                    logits, hidden, *state = self.talker.run(None, inputs)
                if fast:
                    fast.begin(state)
                else:
                    cache = dict(zip(self.cache_names, state))
            past = end
            scores = logits[0, -1]
            scores[-1024:stop] = -np.inf
            scores[stop + 1:] = -np.inf
            for token in seen:
                scores[token] *= 1.05 if scores[token] < 0 else 1 / 1.05
            first = sample(scores)
            if first == stop:
                break
            seen.add(first)
            codes = np.zeros((1, 16), np.int64)
            codes[0, 0] = first
            # Each residual code depends on all the preceding groups in the frame.
            last = np.ascontiguousarray(hidden[:, -1])
            for group in range(1, 16):
                codes[0, group] = sample(self._predict(last, codes, group))
            yield codes[0]
            prompt = self._embed(codes) + self.pad
        else:
            raise TimeoutError("Qwen reached the speech duration limit")

    def _decode(self, frames, start):
        # The causal decoder consumes 25 frames. Retain left context and
        # discard both the already-played prefix and right padding.
        window = np.stack(frames[-25:])
        block = np.resize(window, (1, 25, 16))
        if self.wave:
            pcm = self.wave.decode(block)
        else:
            pcm = self.decoder.run(None, {"audio_codes": block})[0].ravel()
        count = len(window)
        return pcm[(count - (len(frames) - start)) * 1920:count * 1920]

    def stream(self, language, text, wav, transcript, live=True):
        reference = self._reference(wav, transcript)
        target = "japanese" if language == "en" else "english"
        # Preserve the voiced first syllable of "screen" in meeting requests.
        # Use the phonetic reading only for synthesis. Keep displayed text intact.
        if target == "japanese" and text.startswith("画面"):
            text = "がめん" + text[2:]
        prompt = self._prompt(target, text, reference)
        streaming = live and self.wave and self.steps and prompt.shape[1] <= self.steps.size
        frames = []
        start = 0
        # Keep a larger cushion when accelerated playback competes with
        # recognition for the same GPU. Short, isolated turns start sooner.
        threshold = 25
        if streaming:
            threshold = 16 if self.continuous else 11
        for code in self._generate(prompt, min(180, max(90, 6 * len(text)))):
            frames.append(code)
            if len(frames) == 1:
                first = time.perf_counter()
            if len(frames) - start == threshold:
                if streaming and not start:
                    # On overloaded GPUs build a larger cushion before playback.
                    rate = (time.perf_counter() - first) / (len(frames) - 1)
                    if rate > 0.060 and threshold < 20:
                        threshold = 20
                        continue
                yield self._decode(frames, start)
                start = len(frames)
                if streaming:
                    # The first block loses leading silence. Keep the next
                    # block short enough to decode before playback catches up.
                    threshold = 6 if start == 11 else 8
        if not frames:
            raise ValueError("Qwen produced no speech")
        if len(frames) != start:
            yield self._decode(frames, start)

    def generate(self, language, text, wav, transcript):
        return np.concatenate(list(self.stream(language, text, wav, transcript, False)))
