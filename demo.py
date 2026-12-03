"""Quick demo: let the final model solve one new maze and watch the error drop with more passes.

    uv run python demo.py                 # a 25x25 maze, up to 300 passes
    uv run python demo.py --size 33 --seed 2 --passes 1000

Prints the number of wrongly predicted cells after selected passes and draws the maze with the
model's path at the end. Takes about half a minute on a laptop GPU (mostly start-up), a bit longer on a CPU.
"""

import argparse

import numpy as np
import torch

from data import make_mazes
from train import load_lit


def draw(x: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> str:
    """ASCII maze. S/G = start/goal, # = predicted path cell (correct), x = predicted but wrong,
    o = path cell the model missed."""
    n = x.shape[0]
    rows = ["+" + "--+" * n]
    for i in range(n):
        line, below = "|", "+"
        for j in range(n):
            if x[i, j, 4] > 0.5:
                c = "S"
            elif x[i, j, 5] > 0.5:
                c = "G"
            elif pred[i, j] and truth[i, j]:
                c = "#"
            elif pred[i, j]:
                c = "x"
            elif truth[i, j]:
                c = "o"
            else:
                c = " "
            line += f"{c} " + ("|" if x[i, j, 1] > 0.5 else " ")
            below += ("--" if x[i, j, 2] > 0.5 else "  ") + "+"
        rows += [line, below]
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/final.ckpt")
    ap.add_argument("--size", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7, help="which maze (any integer)")
    ap.add_argument("--passes", type=int, default=300)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_lit(args.ckpt).to(device).eval().model
    x, y = make_mazes(args.size, 1, seed=10_000 + args.seed)  # seeds disjoint from train/val/test sets
    print(f"{args.size}x{args.size} maze, path of {int(y.sum())} cells (trained on 5x5 - 12x12, with 30 passes)")

    with torch.no_grad():
        logits, _ = model(x.to(device), n_passes=args.passes, return_all=True)  # [1, P, n, n]
    pred = (logits[0] > 0).cpu().numpy()
    truth = y[0].numpy() > 0.5
    wrong = (pred != truth[None]).reshape(args.passes, -1).sum(1)
    for p in [1, 5, 10, 30, 60, 100, 200, 300, 500, 1000]:
        if p <= args.passes:
            mark = "  <- trained budget" if p == 30 else ""
            print(f"  after {p:4d} passes: {int(wrong[p - 1]):4d} cells wrong{'  (solved)' if wrong[p - 1] == 0 else ''}{mark}")
    print()
    print(draw(x[0].numpy(), pred[-1], truth))


if __name__ == "__main__":
    main()
