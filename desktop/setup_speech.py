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
    subprocess.run(command, check=True)
    if args.qwen_cuda:
        # Keep GPU and CPU builds of ONNX Runtime in separate directories.
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                        "--no-deps", "--upgrade", "--target", str(args.dest / "qwen-cuda"),
                        "-r", str(Path(__file__).with_name("qwen-cuda.txt"))], check=True)
    download(args.dest, qwen_cuda=args.qwen_cuda)
    print(f"Ready in {args.dest}")


if __name__ == "__main__":
    main()
