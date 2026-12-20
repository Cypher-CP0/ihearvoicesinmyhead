"""Install a private CPU or NVIDIA runtime and verify the offline models."""
import argparse
from pathlib import Path
import subprocess
import venv

from download_models import download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(__file__).parent / "speech")
    parser.add_argument("--cuda", action="store_true", help="Enable NVIDIA GPU acceleration")
    parser.add_argument("--qwen-cuda", action="store_true",
                        help="Enable NVIDIA acceleration for Whisper and Qwen3-TTS")
    args = parser.parse_args()
    runtime = args.dest / "engine"
    python = runtime / "Scripts" / "python.exe"
    if not python.exists():
        venv.create(runtime, with_pip=True)
    command = [str(python), "-m", "pip", "install", "--only-binary=:all:",
               "-r", str(Path(__file__).with_name("requirements.txt"))]
    if args.cuda or args.qwen_cuda:
        command.append("nvidia-cublas-cu12==12.6.4.1")
    if args.qwen_cuda:
        command.extend(["onnx==1.20.1", "ml_dtypes==0.5.4"])
    subprocess.run(command, check=True)
    # Isolate sherpa's CPU DLLs from the ONNX Runtime used for voice synthesis.
    subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                    "--upgrade", "--target", str(args.dest / "parakeet-runtime"),
                    "sherpa-onnx==2.0.4"], check=True)
    if args.qwen_cuda:
        # Keep GPU and CPU builds of ONNX Runtime in separate directories.
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                        "--no-deps", "--upgrade", "--target", str(args.dest / "qwen-cuda"),
                        "-r", str(Path(__file__).with_name("qwen-cuda.txt"))], check=True)
    download(args.dest, qwen_cuda=args.qwen_cuda)
    if args.qwen_cuda:
        subprocess.run([str(python), "-I", "-B", str(Path(__file__).with_name("prepare_voice.py")),
                        str(args.dest)], check=True)
    print(f"Ready in {args.dest}")


if __name__ == "__main__":
    main()
