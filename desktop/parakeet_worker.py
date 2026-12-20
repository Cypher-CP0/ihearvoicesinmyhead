# Offline English recognition. Keep the CPU ONNX DLL separate from Qwen's CUDA runtime.
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "parakeet-runtime"))
import sherpa_onnx

model = root / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(model / "encoder.int8.onnx"),
    decoder=str(model / "decoder.int8.onnx"),
    joiner=str(model / "joiner.int8.onnx"),
    tokens=str(model / "tokens.txt"),
    num_threads=4, feature_dim=128, model_type="nemo_transducer",
)

# Each request is a byte count followed by mono 16 kHz float32 PCM.
# Closing the parent pipe also stops this worker on session cancellation.
print("ready", flush=True)
pipe = sys.stdin.buffer
while header := pipe.read(4):
    size = int.from_bytes(header, "little")
    if len(header) != 4 or not 0 < size <= 16000 * 4 * 30:
        break
    data = pipe.read(size)
    if len(data) != size:
        break
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, np.frombuffer(data, dtype="<f4"))
    recognizer.decode_stream(stream)
    result = stream.result
    print(json.dumps([result.text, result.tokens, result.timestamps, result.durations]), flush=True)
