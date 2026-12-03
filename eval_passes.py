"""Per-maze, per-pass evaluation of a checkpoint: how many cells are wrong after every pass.

This produces the data behind figures/results.png (200 test mazes per size, up to 1500 passes):

    uv run python eval_passes.py --sizes 9,13,19,25 --passes 1500 --out figures/data/run10_last_9to25_p1500.pt
    uv run python eval_passes.py --sizes 33 --passes 1500 --out figures/data/run10_last_33_p1500.pt

The output is a dict {size: (wrong[N, P], path_length[N])}, with wrong[i, p] the number of wrongly
predicted cells of maze i after pass p + 1 (0 = solved). On a laptop GPU (Quadro T1000) 33x33 to 1500
passes takes about two hours; 9-25 together about 1.2 hours.
"""

import argparse
import math
import time

import torch

from data import MazeDataModule, load_or_make
from model import set_attn_logit_scale
from train import load_lit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/final.ckpt")
    ap.add_argument("--sizes", default="9,13,19,25,33", help="comma-separated maze sizes")
    ap.add_argument("--passes", type=int, default=1500)
    ap.add_argument("--num-mazes", type=int, default=200, help="test mazes per size (the same set as train.py's eval)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_lit(args.ckpt).to(device).eval().model
    out = {}
    for n in [int(v) for v in args.sizes.split(",")]:
        t0 = time.time()
        # Models trained with Scalable-Softmax scale attention themselves; older ones get eval-time
        # log-length scaling relative to the largest training size (12x12), as in train.py.
        set_attn_logit_scale(model, 1.0 if model.ssmax else max(1.0, math.log(n * n) / math.log(144)))
        # Same seed as train.py's final eval: seed + EVAL_OFFSET + n.
        X, Y = load_or_make(n, args.num_mazes, MazeDataModule.EVAL_OFFSET + n, "data").tensors
        wrong = []
        with torch.no_grad():
            for i in range(0, len(X), args.batch_size):
                x, y = X[i:i + args.batch_size].to(device), Y[i:i + args.batch_size].to(device)
                logits, _ = model(x, n_passes=args.passes, return_all=True)  # [B, P, n, n]
                wrong.append(((logits > 0) != (y[:, None] > 0.5)).flatten(2).sum(-1).cpu())
        W = torch.cat(wrong)
        out[n] = (W, Y.flatten(1).sum(1))
        torch.save(out, args.out)
        solved = {p: round((W[:, p - 1] == 0).float().mean().item(), 3)
                  for p in (30, 120, 500, 1000, 1500) if p <= args.passes}
        print(f"{n}x{n}: solved after passes {solved}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
