"""Build a Python 3.12 x86_64 Lambda archive on Windows or Linux."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
PINS = {
    "ctranslate2==4.9.4": "8bd37fe8d5146685c38b3f09f9d01d4f061096383b3a9f44a7fb8a07d1c78d6c",
    "numpy==2.5.5": "704d819265e5d1064d932968e9ee85fff2103ccc78c05b878c06943ba27b8507",
    "pyyaml==6.0.5": "16aa9de7f6e3f71936a4bd131b00fe968a35c5964ae7a2af6395c69686860426",
    "sentencepiece==0.2.3": "cc3189b79c1ffda767f71b04238c27ac746f3b7abc263eab9a41c4cf46aee49e",
}


def package(dest, wheels):
    with ZipFile(dest, "w", ZIP_DEFLATED) as out:
        for package, digest in PINS.items():
            wheel, = wheels.glob(package.replace("==", "-") + "-cp312-*.whl")
            if hashlib.sha256(wheel.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected wheel for {package}")
            with ZipFile(wheel) as src:
                for file in src.namelist():
                    if not file.endswith("/") and ".data/scripts/" not in file:
                        out.writestr(file, src.read(file))
        for name in ("models.json", "download_models.py", "quickmt.py"):
            out.write(HERE.parent / name, name)
        out.write(HERE / "handler.py", "handler.py")
    with ZipFile(dest) as output:
        if output.testzip() or sum(x.file_size for x in output.infolist()) > 250 * 1024**2:
            raise ValueError("Invalid or oversized archive")
    if dest.stat().st_size > 50 * 1024**2:
        raise ValueError("Archive exceeds direct upload limit")
    print(dest.name, dest.stat().st_size, "bytes")


def stage_local(archive, models):
    """Stage a local-only SAM code directory beside the Linux archive."""
    sys.path.insert(0, str(HERE.parent))
    from download_models import digest

    runtime = archive.parent / "runtime"
    manifest = json.loads((HERE.parent / "models.json").read_text(encoding="utf-8"))
    for name in ("quickmt-en-ja", "quickmt-ja-en"):
        target = runtime / name
        target.mkdir(parents=True, exist_ok=True)
        for filename, checksum in manifest["quickmt/" + name]["files"].items():
            source = models / name / filename
            if not source.is_file() or digest(source, checksum) != checksum:
                raise ValueError(f"Run speech setup to restore {source}")
            shutil.copyfile(source, target / filename)
    with ZipFile(archive) as package_file:
        package_file.extractall(runtime)
    for name in ("template.yaml", "Start Relay SAM.cmd"):
        if archive.parent.resolve() != HERE:
            shutil.copyfile(HERE / name, archive.parent / name)
    print("SAM template ready in", archive.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--local-models", type=Path, help="Include verified QuickMT files for SAM local")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if not args.wheels:
            subprocess.run([sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                            "--no-deps", "--platform", "manylinux_2_27_x86_64",
                            "--platform", "manylinux_2_28_x86_64", "--platform", "manylinux2014_x86_64",
                            "--python-version", "312", "--implementation", "cp", "--abi", "cp312",
                            "--dest", tmp, *PINS], check=True)
        package(args.output, args.wheels or Path(tmp))
    if args.local_models:
        stage_local(args.output, args.local_models)
