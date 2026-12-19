"""Local Qwen3-TTS Base voice prompting for the onnx-community CPU INT4 export."""

import json
import logging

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
        self.decoder = graph("tok_decoder")
        self.role = self._text([cfg["im_start_token_id"], cfg["assistant_token_id"],
                                self.tokenizer.token_to_id("Ċ")])
        self.bos, self.eos, self.pad = np.split(self._text([
            cfg["tts_bos_token_id"], cfg["tts_eos_token_id"], cfg["tts_pad_token_id"]
        ]), 3, axis=1)
        self.cache_names = [i.name for i in self.talker.get_inputs()[3:]]
        self.reference = None
        self.ref_length = 0

    def _text(self, ids):
        return self.text.run(None, {"text_ids": np.array([ids], np.int64)})[0]

    def _codec(self, *ids):
        return self.codec.run(None, {"codec_ids": np.array([ids], np.int64)})[0]

    def _embed(self, codes):
        return self.residual.run(None, {"codec_ids": codes})[0][None]

    def _reference(self, wav, transcript):
        # Cache one prompt per session. Prefer a longer phrase to a short greeting.
        if self.reference is None or (self.ref_length < 72000 and len(wav) > self.ref_length):
            speaker = self.speaker.run(None, {"audio": wav[None]})[0].reshape(1, 1, -1)
            blocks = np.pad(wav, (0, -len(wav) % 24000)).reshape(-1, 1, 1, 24000)
            codes = np.concatenate([self.encoder.run(None, {"audio": b})[0][0] for b in blocks])
            # Each 1 s window rounds up to 13 frames. Drop the padded final frames.
            codes = codes[:13 * (len(blocks) - 1) + ((len(wav) - 1) % 24000) // 1920 + 1]
            self.reference = speaker, self.tokenizer.encode(transcript).ids, self._embed(codes)
            self.ref_length = len(wav)
        return self.reference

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
        frames = []
        seen = set()
        for _ in range(limit):
            end = past + prompt.shape[1]
            logits, hidden, *state = self.talker.run(None, {
                "inputs_embeds": prompt,
                "position_ids": np.tile(np.arange(past, end, dtype=np.int64), (3, 1, 1)),
                "attention_mask": np.ones((1, end), np.int64),
                **cache,
            })
            past, cache = end, dict(zip(self.cache_names, state))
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
            frames.append(codes[0])
            prompt = self._embed(codes) + self.pad
        else:
            raise ValueError("Qwen reached the speech duration limit")
        if not frames:
            raise ValueError("Qwen produced no speech")
        return np.stack(frames)

    def _decode(self, frames):
        # Fixed-size decoder. Give the last block left context rather than padding its start.
        chunks = []
        for start in range(0, len(frames), 25):
            end = min(start + 25, len(frames))
            window = frames[max(0, end - 25):end]
            offset = len(window) - (end - start)
            block = np.resize(window, (1, 25, 16))
            pcm = self.decoder.run(None, {"audio_codes": block})[0].ravel()
            chunks.append(pcm[offset * 1920:len(window) * 1920])
        return np.concatenate(chunks)

    def generate(self, language, text, wav, transcript):
        """Input and output are mono float32 at 24 kHz. Language is the mic language."""
        reference = self._reference(wav, transcript)
        target = "japanese" if language == "en" else "english"
        prompt = self._prompt(target, text, reference)
        codes = self._generate(prompt, min(180, max(55, 4 * len(text))))
        return self._decode(codes)
