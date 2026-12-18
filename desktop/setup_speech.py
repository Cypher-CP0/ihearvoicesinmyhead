"""Fetch pinned Windows x64 Vosk runtime and small speech models. No pip installs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

WHEEL = "vosk-0.3.45-py3-none-win_amd64.whl"
FILES = {
    WHEEL: "6994ddc68556c7e5730c3b6f6bad13320e3519b13ce3ed2aa25a86724e7c10ac",
    "vosk-model-small-en-us-0.15.zip": "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
    "vosk-model-small-ja-0.22.zip": "efa092d280153a77615e9e0c7d7283e93e600de3d19d3bec686c57ef19d52eac",
}


def fetch(name, cache):
    archive = cache / name
    if not archive.is_file():
        if name == WHEEL:
            with urlopen("https://pypi.org/pypi/vosk/0.3.45/json", timeout=60) as response:
                url = next(x["url"] for x in json.load(response)["urls"] if x["filename"] == name)
        else:
            url = "https://alphacephei.com/vosk/models/" + name
        with urlopen(url, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
    with archive.open("rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != FILES[name]:
            raise ValueError(f"Checksum mismatch for {name}. Delete the cached file and retry.")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(__file__).parent / "speech")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        cache = args.cache or Path(temp)
        cache.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            print(f"Checking {name}", flush=True)
            with ZipFile(fetch(name, cache)) as archive:
                for item in archive.namelist():
                    if name != WHEEL or item.endswith(".dll"):
                        archive.extract(item, args.dest)
    print(f"Speech files ready in {args.dest}")


if __name__ == "__main__":
    main()
