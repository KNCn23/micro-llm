"""Train the float32 transformer in NumPy  ->  models/model.npz

Run scripts/prepare.py first. Logs train loss and held-out loss.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from microllm import data  # noqa: E402
from microllm import model as M  # noqa: E402


def batch(tokens, rng, B, T):
    starts = rng.integers(0, tokens.size - T - 1, B)
    x = np.stack([tokens[s:s + T] for s in starts]).astype(np.int64)
    y = np.stack([tokens[s + 1:s + T + 1] for s in starts]).astype(np.int64)
    return x, y


def heldout_loss(p, cfg, tokens, B=16, n=8):
    rng = np.random.default_rng(123)           # same windows every time
    return float(np.mean([M.forward(p, cfg, *batch(tokens, rng, B, cfg.ctx))[1]
                          for _ in range(n)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--out", default="models/model.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    merges = [tuple(m) for m in json.loads((data.DATA_DIR / "merges.json").read_text())]
    train = np.load(data.DATA_DIR / "train.npy")
    held = np.load(data.DATA_DIR / "heldout.npy")
    cfg = M.Config(vocab=256 + len(merges) + 1, dim=args.dim, n_layers=args.layers,
                   n_heads=args.heads, hidden=4 * args.dim, ctx=args.ctx)
    p = M.init_params(cfg, seed=args.seed)
    print(cfg, f"params={M.n_params(p):,}", flush=True)

    opt = M.AdamW(p)
    rng = np.random.default_rng(args.seed)
    warm = 200
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if step < warm:
            lr = args.lr * step / warm
        else:                                   # cosine decay to 10%
            f = (step - warm) / max(1, args.steps - warm)
            lr = args.lr * (0.1 + 0.45 * (1 + np.cos(np.pi * f)))
        x, y = batch(train, rng, args.batch, cfg.ctx)
        _, loss, cache = M.forward(p, cfg, x, y)
        g = M.backward(p, cfg, cache)
        M.clip_grads(g, 1.0)
        opt.step(p, g, lr)
        if step % 100 == 0 or step == 1:
            msg = f"step {step:5d}  loss {loss:.3f}  lr {lr:.2e}  {time.time() - t0:6.0f} s"
            if step % 500 == 0:
                msg += f"  held-out {heldout_loss(p, cfg, held):.3f}"
            print(msg, flush=True)
        if step % 1000 == 0 or step == args.steps:
            M.save(args.out, p, cfg, merges)
    print(f"final held-out loss {heldout_loss(p, cfg, held):.3f}")


if __name__ == "__main__":
    main()
