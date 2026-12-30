"""models/model.npz  ->  models/model_fp32.mllm + models/model_int8.mllm"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from microllm import export  # noqa: E402
from microllm import model as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "model.npz"))
    ap.add_argument("--out", default=str(ROOT / "models"))
    args = ap.parse_args()
    p, cfg, merges = M.load(args.ckpt)
    for name, int8 in (("model_fp32.mllm", False), ("model_int8.mllm", True)):
        n = export.write(Path(args.out) / name, p, cfg, merges, int8)
        print(f"{name}: {n:,} bytes")


if __name__ == "__main__":
    main()
