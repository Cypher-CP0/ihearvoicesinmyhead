"""Private synchronous function. The runtime caches only model data."""
from functools import lru_cache
import json
import os
from pathlib import Path

from download_models import install
from quickmt import Translator


@lru_cache(maxsize=2)
def translator(language):
    name = {"en": "quickmt-en-ja", "ja": "quickmt-ja-en"}[language]
    if os.getenv("AWS_SAM_LOCAL") == "true":
        return Translator(Path(__file__).parent / name)
    repo = "quickmt/" + name
    path = Path(__file__).with_name("models.json")
    if not path.is_file():  # Source checkout, before packaging.
        path = path.parent.parent / "models.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    root = Path("/tmp/relay")
    install(root, (repo, manifest[repo]))
    return Translator(root / name)


def translate(event, context):
    language, text = event.get("language"), event.get("text")
    if language not in ("en", "ja") or not isinstance(text, str) or not 0 < len(text.strip()) <= 2000:
        raise ValueError("Expected English or Japanese text, up to 2000 characters")
    result = translator(language)(text)
    if os.getenv("AWS_SAM_LOCAL") == "true":
        target = "ja" if language == "en" else "en"
        print(f"Relay QuickMT {language} -> {target} | {len(text)} input characters", flush=True)
    return {"translation": result}
