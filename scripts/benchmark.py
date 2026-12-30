"""Measure FP32 vs INT8: file size, speed and quality, all with the C runtime.

  python scripts/benchmark.py --exe c/micro_llm  ->  results/benchmark.md

Quality is measured on the held-out 5% of stories (never trained on):
perplexity, next-token top-1 accuracy, and how often greedy INT8 output
equals greedy FP32 output. Speed is single-threaded forward passes per
second, the median of three runs.
"""
import argparse
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from microllm import data  # noqa: E402
from microllm import model as M  # noqa: E402

MODELS = {"fp32": ROOT / "models" / "model_fp32.mllm",
          "int8": ROOT / "models" / "model_int8.mllm"}


def c_ppl(exe, model, tokens, max_tokens=None):
    args = [exe, "ppl", str(model), str(tokens)]
    if max_tokens:
        args += ["--max-tokens", str(max_tokens)]
    out = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return {k: float(v) for k, v in re.findall(r"(\w+/?\w*) ([\d.]+)", out)}


def numpy_ppl(ckpt, toks, ctx):
    """Same windows as the C ppl command, with the float training model."""
    p, cfg, _ = M.load(ckpt)
    n = (toks.size - 1) // ctx
    x = toks[:n * ctx].reshape(n, ctx).astype(np.int64)
    y = toks[1:n * ctx + 1].reshape(n, ctx).astype(np.int64)
    losses = [M.forward(p, cfg, x[i:i + 64], y[i:i + 64])[1] * len(x[i:i + 64])
              for i in range(0, n, 64)]
    return float(np.exp(sum(losses) / n))


def greedy(exe, model, prompt, n):
    out = subprocess.run([exe, "generate", str(model), "-p", prompt, "-n", str(n),
                          "-t", "0", "--ids"], capture_output=True, text=True, check=True)
    return out.stdout.split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(ROOT / "c" / "micro_llm"))
    ap.add_argument("--compiler", default="")
    ap.add_argument("--machine", default=platform.processor() or platform.machine())
    args = ap.parse_args()

    held = np.load(data.DATA_DIR / "heldout.npy")
    tokfile = data.DATA_DIR / "heldout.u16"
    held.astype("<u2").tofile(tokfile)
    _, held_stories = data.split()

    rows = {}
    for name, path in MODELS.items():
        q = c_ppl(args.exe, path, tokfile)
        speed = statistics.median(
            c_ppl(args.exe, path, tokfile, 20000)["tok/s"] for _ in range(3))
        rows[name] = dict(size=path.stat().st_size, ppl=q["ppl"], top1=q["top1"],
                          tokens=int(q["tokens"]), speed=speed)
        print(name, rows[name], flush=True)

    ref_ppl = numpy_ppl(ROOT / "models" / "model.npz", held, 128)

    prompts = [" ".join(s.split()[:6]) for s in held_stories[:50]]
    same, prefix = 0, []
    for pr in prompts:
        a = greedy(args.exe, MODELS["fp32"], pr, 40)
        b = greedy(args.exe, MODELS["int8"], pr, 40)
        same += a == b
        k = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
        prefix.append(k)

    f, i = rows["fp32"], rows["int8"]
    md = f"""| | FP32 | INT8 |
|---|---:|---:|
| Model file | {f['size']:,} B | {i['size']:,} B ({f['size'] / i['size']:.2f}x smaller) |
| Speed (forward passes/s, 1 thread) | {f['speed']:,.0f} | {i['speed']:,.0f} ({i['speed'] / f['speed']:.2f}x) |
| Held-out perplexity | {f['ppl']:.3f} | {i['ppl']:.3f} ({100 * (i['ppl'] / f['ppl'] - 1):+.2f}%) |
| Held-out next-token top-1 | {100 * f['top1']:.2f}% | {100 * i['top1']:.2f}% |

- Held-out set: {len(held_stories):,} stories, {f['tokens']:,} predicted tokens, windows of 128.
- NumPy float model on the same windows: perplexity {ref_ppl:.3f} (C FP32: {f['ppl']:.3f}).
- Greedy, 40 tokens from 50 held-out story openings: INT8 output identical to FP32
  for {same}/50 prompts; on average the first {np.mean(prefix):.1f} tokens agree.
- Speed: median of 3 runs over 20,000 tokens, average context 64 tokens.
  {args.machine}, {args.compiler or 'cc'} -O2, {platform.system()}.
"""
    out = ROOT / "results" / "benchmark.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(md, encoding="utf-8", newline="\n")
    print(md)


if __name__ == "__main__":
    main()
