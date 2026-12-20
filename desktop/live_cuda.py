"""Fixed-shape GPU inference for one live voice session, on its voice thread."""

import numpy as np


def cuda_prefill(folder, ort):
    """Use a second, dynamic talker for prompt processing only if it fits."""
    import ctypes

    dll = folder / "qwen-cuda/nvidia/cuda_runtime/bin/cudart64_12.dll"
    if not dll.is_file():
        return None
    runtime = ctypes.CDLL(str(dll.resolve()))
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    # Peak demand is ~400 MiB on top of Whisper and the streaming graphs.
    if runtime.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total)) or free.value < 800 * 1024**2:
        return None
    path = folder / "Qwen3-TTS-12Hz-0.6B-Base/cpu_int4/talker_cache.onnx"
    session = cuda_graph(ort, path, capture=False)
    # Initialize dynamic kernels before live audio begins.
    empty = np.empty((1, 8, 0, 128), np.float32)
    session.run(None, {
        "inputs_embeds": np.ones((1, 64, 1024), np.float32),
        "position_ids": np.tile(np.arange(64, dtype=np.int64), (3, 1, 1)),
        "attention_mask": np.ones((1, 64), np.int64),
        **{key.name: empty for key in session.get_inputs()[3:]},
    })
    return session


def cuda_graph(ort, path, decoder=False, capture=True):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 4
    if decoder:
        # Pad fusion would recreate the asymmetric convolutions cuDNN rejects.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=[
        ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested",
                                   "cudnn_conv_use_max_workspace": "0",
                                   "cudnn_conv_algo_search": "HEURISTIC",
                                   "enable_cuda_graph": "1" if capture else "0"}),
        "CPUExecutionProvider",
    ])
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA unavailable")
    session.disable_fallback()
    return session


class CudaSteps:
    """Update each layer’s history in place after its attention input is assembled."""
    size = 160

    def __init__(self, path, ort):
        self.session = cuda_graph(ort, path)
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        new = ort.OrtValue.ortvalue_from_shape_and_type
        self.prompt = new([1, 1, 1024], np.float32, "cuda", 0)
        self.position = new([3, 1, 1], np.int64, "cuda", 0)
        self.mask = new([1, 1, 1, self.size + 1], np.float32, "cuda", 0)
        self.scores = new([1, 1, 3072], np.float32, "cuda", 0)
        self.hidden = new([1, 1, 1024], np.float32, "cuda", 0)
        self.cache = [new([1, 8, self.size, 128], np.float32, "cuda", 0)
                      for _ in inputs[3:]]
        self.binding = self.session.io_binding()
        values = [self.prompt, self.position, self.mask, *self.cache]
        for key, value in zip(inputs, values):
            self.binding.bind_ortvalue_input(key.name, value)
        # The graph reads each history once into a separate concatenation.
        # Its trailing slice can then be written back to that same device buffer.
        for key, value in zip(outputs, [self.scores, self.hidden, *self.cache]):
            self.binding.bind_ortvalue_output(key.name, value)
        self.begin([np.zeros((1, 8, 1, 128), np.float32)] * len(self.cache))
        self.run(np.ones((1, 1, 1024), np.float32))

    def begin(self, state):
        self.length = state[0].shape[2]
        tmp = np.zeros((1, 8, self.size, 128), np.float32)
        for target, value in zip(self.cache, state):
            tmp[:, :, -self.length:] = value
            target.update_inplace(tmp)

    def run(self, prompt):
        self.prompt.update_inplace(np.ascontiguousarray(prompt))
        self.position.update_inplace(np.full((3, 1, 1), self.length, np.int64))
        mask = np.zeros((1, 1, 1, self.size + 1), np.float32)
        mask[..., :max(0, self.size - self.length)] = -10000
        self.mask.update_inplace(mask)
        self.session.run_with_iobinding(self.binding)
        self.length += 1
        return self.scores.numpy(), self.hidden.numpy()


class CudaDecoder:
    def __init__(self, path, ort):
        self.session = cuda_graph(ort, path, decoder=True)
        new = ort.OrtValue.ortvalue_from_shape_and_type
        self.codes = new([1, 25, 16], np.int64, "cuda", 0)
        self.audio = new([1, 1, 48000], np.float32, "cuda", 0)
        self.binding = self.session.io_binding()
        self.binding.bind_ortvalue_input("audio_codes", self.codes)
        self.binding.bind_ortvalue_output(self.session.get_outputs()[0].name, self.audio)
        self.decode(np.ones((1, 25, 16), np.int64))

    def decode(self, block):
        self.codes.update_inplace(block)
        self.session.run_with_iobinding(self.binding)
        return self.audio.numpy().ravel()
