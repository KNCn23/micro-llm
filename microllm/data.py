"""TinyStories download and loading (stdlib only).

We use one file of the TinyStories dataset (Eldan & Li, 2023), the GPT-4
validation split of V2 (22.5 MB, CDLA-Sharing-1.0). It is not committed to
the repository; `scripts/fetch_data.py` downloads it into data/.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FILE_NAME = "TinyStoriesV2-GPT4-valid.txt"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
       f"{REVISION}/{FILE_NAME}")
SHA256 = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
SIZE = 22_502_601

HELD_OUT_FRACTION = 0.05   # the last 5% of stories are never trained on


def data_path() -> Path:
    return DATA_DIR / FILE_NAME


def fetch() -> Path:
    path = data_path()
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"downloading {URL} ({SIZE / 1e6:.1f} MB)")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{path}: sha256 mismatch ({digest})")
    return path


def load_stories() -> list[str]:
    """All complete, ASCII-only stories, in file order."""
    text = data_path().read_text(encoding="utf-8")
    parts = text.split("<|endoftext|>")
    # The file starts in the middle of a story: drop that fragment.
    stories = [p.strip() for p in parts[1:]]
    return [s for s in stories if s and s.isascii()]


def split() -> tuple[list[str], list[str]]:
    """(train, held_out): a fixed split by position, no shuffling."""
    stories = load_stories()
    n_held = int(len(stories) * HELD_OUT_FRACTION)
    return stories[:-n_held], stories[-n_held:]
