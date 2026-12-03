"""Main results figure: % of mazes solved exactly vs number of passes, per maze size (final model).

Reads per-maze, per-pass error counts (200 test mazes per size, up to 1500 passes) for
checkpoints/final.ckpt, made with eval_passes.py (see its docstring for the two commands).

    uv run python figures/make_results.py         # writes figures/results.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import GRID, TEXT, TEXT_2  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = [OUT / "data/run10_last_9to25_p1500.pt", OUT / "data/run10_last_33_p1500.pt"]
TRAINED = 30
# ordinal blue ramp (validated: monotone lightness, light end >= 2:1 on white): small maze = light
COLORS = {9: "#84b9f3", 13: "#519ced", 19: "#257de0", 25: "#1b64be", 33: "#0e3d7e"}


def main():
    curves = {}
    for f in DATA:
        for n, (W, _) in torch.load(f, weights_only=False).items():
            curves[n] = 100 * (W == 0).float().mean(0).numpy()  # % solved after each pass
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    P = np.arange(1, 1501)
    ax.axvspan(TRAINED, 1500, color="#f3f7fd", zorder=0)
    ax.axvline(TRAINED, color=TEXT_2, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(TRAINED * 0.92, 103, "trained with\n30 passes", ha="right", va="bottom", fontsize=10, color=TEXT_2)
    ax.text(TRAINED * 1.12, 103, "beyond the training budget: thinking longer", ha="left", va="bottom",
            fontsize=10, color=TEXT_2)

    label_y = {9: 107, 13: 101, 19: 95, 25: 89, 33: 61.5}
    for n in sorted(curves):
        c = curves[n]
        ax.plot(P[: len(c)], c, color=COLORS[n], lw=2.2, zorder=3, solid_capstyle="round")
        ax.plot([TRAINED], [c[TRAINED - 1]], "o", ms=6, mfc=COLORS[n], mec="white", mew=1.5, zorder=4)
        trained = "trained size" if n == 9 else "never seen"
        ax.annotate(f"{n}×{n}  {c[-1]:.1f}%".replace(".0%", "%"), xy=(1500, c[-1]), xytext=(1700, label_y[n]), va="center",
                    ha="left", fontsize=10.5, color=TEXT, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COLORS[n], lw=1, shrinkA=0, shrinkB=2))
        print(f"{n}: @30 {c[TRAINED - 1]:.1f}%  @120 {c[119]:.1f}%  @500 {c[499]:.1f}%  @1500 {c[-1]:.1f}%  ({trained})")

    ax.set_xscale("log")
    ax.set_xlim(1, 1500)
    ax.set_ylim(0, 112)
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000, 1500])
    ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1000", ""])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels([f"{v}%" for v in [0, 20, 40, 60, 80, 100]])
    ax.set_xlabel("passes through the loop at test time (log scale)", fontsize=11, color=TEXT)
    ax.set_ylabel("mazes solved exactly", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=10)
    fig.text(0.09, 0.955, "Bigger mazes need more passes, and the model uses them", fontsize=14,
             weight="bold", color=TEXT)
    fig.text(0.09, 0.915, "Trained on 5×5 – 12×12 with 30 passes · 200 test mazes per size · "
             "dots mark the trained 30 passes", fontsize=10, color=TEXT_2)
    fig.subplots_adjust(left=0.09, right=0.85, top=0.84, bottom=0.11)
    fig.savefig(OUT / "results.png", facecolor="white")
    print("wrote", OUT / "results.png")


if __name__ == "__main__":
    main()
