"""Infographic for sections 1-2: the loop (parameters vs compute) and the training losses (stop-gradient,
progressive loss).

    uv run python figures/make_infographic.py     # writes figures/infographic.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import BLUE, BLUE_LIGHT, GRAY_BOX, GRAY_EDGE, ORANGE, TEXT, TEXT_2  # noqa: E402

OUT = Path(__file__).resolve().parent

# Parameter counts of the final model: embed 896, prelude 213,572, cores 427,144 (2 blocks),
# injection 24,832, coda 213,572, head 129.  Unrolled over T passes, the network computes like a
# non-looped stack with  prelude + T x (core + injection) + coda  parameters.
STORED = 880_145
FIXED = 896 + 213_572 + 213_572 + 129
PER_PASS = 427_144 + 24_832
unrolled = lambda T: FIXED + T * PER_PASS          # 30 -> 14.0M, 1500 -> 678M

NOGRAD_FC, NOGRAD_EC = "#e9e9e9", "#b5b5b5"
ORANGE_LIGHT = "#fde3d5"


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.08, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                lw=lw, zorder=z, ls=ls))


def arrow(ax, a, b, color=GRAY_EDGE, lw=1.6, rad=0.0, ms=13, z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


def brace(ax, x0, x1, y, text, color=TEXT_2, up=False, fs=11):
    d = 0.12 if up else -0.12
    ax.plot([x0, x0, x1, x1], [y, y + d, y + d, y], color=color, lw=1.2, zorder=3)
    ax.text((x0 + x1) / 2, y + d + (0.12 if up else -0.12), text, ha="center", va="bottom" if up else "top",
            fontsize=fs, color=color)


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 10.4), dpi=110, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    # ------------------------------------------------------------------ 1. the loop
    ax.text(0.35, 9.95, "1", fontsize=22, weight="bold", color=BLUE, va="center")
    ax.text(0.8, 9.95, "One small network, run many times", fontsize=19, weight="bold", color=TEXT, va="center")

    # compact looped network
    y0 = 7.55
    rbox(ax, 0.35, y0, 1.0, 0.8, GRAY_BOX, GRAY_EDGE)
    ax.text(0.85, y0 + 0.4, "prelude", ha="center", va="center", fontsize=11, color=TEXT)
    rbox(ax, 1.85, y0 - 0.1, 1.3, 1.0, BLUE_LIGHT, BLUE, lw=2)
    ax.text(2.5, y0 + 0.4, "core", ha="center", va="center", fontsize=12, color=TEXT, weight="bold")
    rbox(ax, 3.65, y0, 1.0, 0.8, GRAY_BOX, GRAY_EDGE)
    ax.text(4.15, y0 + 0.4, "coda", ha="center", va="center", fontsize=11, color=TEXT)
    arrow(ax, (1.35, y0 + 0.4), (1.85, y0 + 0.4))
    arrow(ax, (3.15, y0 + 0.4), (3.65, y0 + 0.4))
    arrow(ax, (2.95, y0 + 0.9), (2.05, y0 + 0.9), color=BLUE, lw=2.4, rad=0.9, ms=17)
    ax.text(2.5, y0 + 1.75, "× T passes", ha="center", fontsize=12, color=BLUE, weight="bold")
    ax.text(2.5, y0 - 0.55, "what is stored:\n4 blocks", ha="center", va="top", fontsize=11, color=TEXT_2)

    ax.text(5.2, y0 + 0.4, "=", fontsize=30, color=TEXT_2, ha="center", va="center")

    # unrolled network
    xs = 5.75
    rbox(ax, xs, y0 + 0.05, 0.75, 0.7, GRAY_BOX, GRAY_EDGE)
    ax.text(xs + 0.375, y0 + 0.4, "prelude", ha="center", va="center", fontsize=8.5, color=TEXT)
    x = xs + 0.95
    w, g = 0.36, 0.07
    shown = list(range(1, 13)) + [None, 29, 30]
    first_core = x
    for k in shown:
        if k is None:
            ax.text(x + 0.25, y0 + 0.4, "…", ha="center", va="center", fontsize=16, color=BLUE)
            x += 0.5 + g
            continue
        rbox(ax, x, y0 - 0.05, w, 0.9, BLUE_LIGHT, BLUE, lw=1.2, r=0.05)
        ax.text(x + w / 2, y0 + 0.4, str(k), ha="center", va="center", fontsize=8.5, color=BLUE)
        x += w + g
    last_core = x - g
    rbox(ax, x + 0.08, y0 + 0.05, 0.75, 0.7, GRAY_BOX, GRAY_EDGE)
    ax.text(x + 0.455, y0 + 0.4, "coda", ha="center", va="center", fontsize=8.5, color=TEXT)
    # the maze is fed into every pass
    for xx in [first_core + i * (w + g) + w / 2 for i in range(12)]:
        ax.plot([xx, xx], [y0 + 0.85, y0 + 1.05], color=GRAY_EDGE, lw=0.8, zorder=1)
    ax.plot([xs + 0.375, last_core - w / 2], [y0 + 1.05, y0 + 1.05], color=GRAY_EDGE, lw=0.8, zorder=1)
    ax.plot([xs + 0.375, xs + 0.375], [y0 + 0.75, y0 + 1.05], color=GRAY_EDGE, lw=0.8, zorder=1)
    ax.text((xs + last_core) / 2, y0 + 1.2, "the encoded maze is fed into every pass", ha="center",
            fontsize=10, color=TEXT_2)
    brace(ax, first_core, last_core, y0 - 0.15,
          "unrolled: every pass is the same core with the same weights (here T = 30)", color=BLUE, fs=11)

    # stat tiles: stored parameters vs parameters' worth of compute
    tiles = [
        ("0.88M", "parameters stored", "4 transformer blocks", TEXT),
        (f"{unrolled(30) / 1e6:.0f}M", "parameters' worth of compute", "at 30 passes (training): 62 blocks deep", BLUE),
        (f"{unrolled(1500) / 1e6:.0f}M", "parameters' worth of compute", "at 1500 passes (test): 3002 blocks deep", BLUE),
    ]
    tx, tw = 0.35, 4.95
    for big, line1, line2, col in tiles:
        rbox(ax, tx, 5.05, tw, 1.45, "white", "#d9d9d9", lw=1.2, r=0.12)
        ax.text(tx + 0.3, 5.95, big, fontsize=30, weight="bold", color=col, va="center")
        ax.text(tx + 0.3, 5.42, line1, fontsize=12, color=TEXT, va="center")
        ax.text(tx + 0.3, 5.17, line2, fontsize=10, color=TEXT_2, va="center")
        tx += tw + 0.3
    ax.text(5.475, 5.78, "→", fontsize=24, color=TEXT_2, ha="center", va="center")
    ax.text(10.725, 5.78, "→", fontsize=24, color=TEXT_2, ha="center", va="center")

    ax.plot([0.35, 15.65], [4.65, 4.65], color="#e0e0e0", lw=1.2)

    # ------------------------------------------------------------------ 2. training
    ax.text(0.35, 4.2, "2", fontsize=22, weight="bold", color=BLUE, va="center")
    ax.text(0.8, 4.2, "How to make it learn", fontsize=19,
            weight="bold", color=TEXT, va="center")

    px0, pw, pg = 2.9, 0.33, 0.045

    def pass_row(y, n_nograd, n_grad, label, sub):
        ax.text(0.35, y + 0.42, label, fontsize=13, weight="bold", color=TEXT, va="center")
        ax.text(0.35, y + 0.2, sub, fontsize=10, color=TEXT_2, va="top")
        x = px0
        for i in range(n_nograd + n_grad):
            grad = i >= n_nograd
            rbox(ax, x, y, pw, 0.55, ORANGE_LIGHT if grad else NOGRAD_FC, ORANGE if grad else NOGRAD_EC,
                 lw=1.3 if grad else 1.0, r=0.04)
            ax.text(x + pw / 2, y + 0.275, str(i + 1), ha="center", va="center", fontsize=7.5,
                    color=ORANGE if grad else TEXT_2)
            x += pw + pg
        end = x - pg
        stop_x = px0 + n_nograd * (pw + pg) - pg / 2
        # loss
        lx = end + 0.75
        ax.add_patch(Circle((lx, y + 0.275), 0.3, fc="white", ec=TEXT, lw=1.5, zorder=3))
        ax.text(lx, y + 0.275, "loss", ha="center", va="center", fontsize=9.5, color=TEXT, zorder=4)
        arrow(ax, (end + 0.05, y + 0.275), (lx - 0.3, y + 0.275), color=TEXT, lw=1.3, ms=11)
        # gradient flows back from the loss and stops at the stop-gradient line
        arrow(ax, (lx - 0.1, y + 0.58), (stop_x + 0.06, y + 0.72), color=ORANGE, lw=2.2, rad=0.12, ms=15)
        ax.text((lx + stop_x) / 2 + 0.3, y + 0.95, "gradient", ha="center", va="bottom", fontsize=9.5,
                color=ORANGE)
        ax.plot([stop_x, stop_x], [y - 0.05, y + 0.85], color=ORANGE, lw=2.2, ls=(0, (3, 2)), zorder=4)
        ax.text(stop_x - 0.08, y + 0.95, "stop-gradient", ha="right", va="bottom", fontsize=9.5, color=ORANGE,
                weight="bold")
        return end, stop_x

    y_full = 2.9
    end, stop = pass_row(y_full, 25, 5, "Limited backprop", "loss after 30 passes,\ngradient through the last 5")
    brace(ax, px0, stop - pg, y_full - 0.12, "25 passes without gradient", fs=10)
    brace(ax, stop + pg / 2, end, y_full - 0.12, "5 with gradient", color=ORANGE, fs=10)

    y_prog = 0.95
    end, stop = pass_row(y_prog, 12, 7, "+ Progressive loss", "added next to it: random\nstart, random length")
    brace(ax, px0, stop - pg, y_prog - 0.12, "n passes without gradient (random 0–29, here 12)", fs=10)
    brace(ax, stop + pg / 2, end, y_prog - 0.12, "k with gradient (random 1–(30−n), here 7)", color=ORANGE, fs=10)

    # legend + total loss + why
    lx = 11.9
    rbox(ax, lx, 4.05, 0.3, 0.3, NOGRAD_FC, NOGRAD_EC, r=0.04)
    ax.text(lx + 0.42, 4.2, "pass, no gradient", fontsize=10.5, color=TEXT_2, va="center")
    rbox(ax, lx + 2.05, 4.05, 0.3, 0.3, ORANGE_LIGHT, ORANGE, r=0.04)
    ax.text(lx + 2.47, 4.2, "pass, with gradient", fontsize=10.5, color=TEXT_2, va="center")

    tx = 11.75
    ax.text(tx, 1.95, "total loss = ½ · 30-pass + ½ · progressive", fontsize=12.5, color=TEXT,
            weight="bold", va="center")
    lines = ["• limited backprop: the gradient goes through",
             "  5 copies of the core instead of 30 → stable",
             "• progressive: random start state, scored after",
             "  a random number of passes → the core learns",
             "  to improve any state, so extra passes help"]
    for i, t in enumerate(lines):
        ax.text(tx, 1.5 - i * 0.29, t, fontsize=10.5, color=TEXT_2, va="center")

    fig.savefig(OUT / "infographic.png", facecolor="white")
    print("wrote", OUT / "infographic.png", f"(unrolled 30: {unrolled(30):,}, 1500: {unrolled(1500):,})")


if __name__ == "__main__":
    main()
