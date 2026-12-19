"""Download pinned speech, translation and voice model assets."""
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError
from concurrent.futures import ThreadPoolExecutor
from shutil import copyfileobj


def digest(path, expected):
    # Hugging Face exposes SHA256 for LFS objects and Git blob IDs for small files.
    with path.open("rb") as f:
        if len(expected) == 64:
            return hashlib.file_digest(f, "sha256").hexdigest()
        blob = f.read()
        return hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()


def install(root, item):
    repo, meta = item
    folder = root / repo.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in meta["files"].items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and digest(path, checksum) == checksum:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{meta['revision']}/{name}"
        tmp = path.with_suffix(path.suffix + ".part")
        for attempt in range(3):
            try:
                print(f"Fetching {repo}/{name}", flush=True)
                with urlopen(url, timeout=120) as response, tmp.open("wb") as f:
                    copyfileobj(response, f, 1024 * 1024)
                if digest(tmp, checksum) != checksum:
                    raise ValueError(f"Checksum mismatch for {name}")
                tmp.replace(path)
                break
            except (URLError, OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)


def download(root, qwen_cuda=False):
    manifest = json.loads(Path(__file__).with_name("models.json").read_text())
    files = [
        (repo, {"revision": meta["revision"], "files": {name: checksum}})
        for repo, meta in manifest.items()
        for name, checksum in meta["files"].items()
        if qwen_cuda or not name.startswith("cuda_fp32/")
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda item: install(root, item), files))


if __name__ == "__main__":
    download(Path(sys.argv[1]))
