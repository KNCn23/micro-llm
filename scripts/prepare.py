"""Train the BPE tokenizer on the training stories and tokenise both splits.

Writes data/merges.json, data/train.npy, data/heldout.npy and
data/heldout.txt (the held-out stories, used by the C perplexity check).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from microllm import data  # noqa: E402
from microllm.tokenizer import Tokenizer  # noqa: E402


def stream(tok, stories):
    out = []
    for s in stories:
        out.append(tok.eos)
        out.extend(tok.encode(s))
    out.append(tok.eos)
    return np.array(out, dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=1024)
    args = ap.parse_args()

    data.fetch()
    train, held = data.split()
    print(f"stories: {len(train)} train, {len(held)} held out")

    t0 = time.time()
    tok = Tokenizer.train(train, n_merges=args.vocab - 257, verbose=True)
    print(f"tokenizer: {tok.vocab_size} tokens in {time.time() - t0:.0f} s")
    (data.DATA_DIR / "merges.json").write_text(json.dumps(tok.merges))

    tr, he = stream(tok, train), stream(tok, held)
    np.save(data.DATA_DIR / "train.npy", tr)
    np.save(data.DATA_DIR / "heldout.npy", he)
    (data.DATA_DIR / "heldout.txt").write_text(
        "\n\n".join(held) + "\n", encoding="utf-8", newline="\n")
    n_chars = sum(len(s) for s in train)
    print(f"tokens: {tr.size} train, {he.size} held out "
          f"({n_chars / tr.size:.2f} chars per token)")


if __name__ == "__main__":
    main()
