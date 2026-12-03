"""Opening figure: input maze -> looped network with a pass counter -> the prediction after that pass.

    uv run python figures/make_hero.py            # writes figures/hero.gif and two stills (hero_still*.png, not versioned)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "figures"))
from style import BLUE, BLUE_LIGHT, GRAY_BOX, GRAY_EDGE, START as GREEN, GOAL, TEXT, TEXT_2, maze_image  # noqa: E402

CKPT = ROOT / "checkpoints/final.ckpt"   # the final model
N, IDX = 33, 3          # 33x33 eval maze #3: path of 374 cells, first solved at pass 90, stays solved
PASSES = 110            # frames: pass 1 .. PASSES
TRAINED = 30
OUT = ROOT / "figures"


def get_probs():
    cache = OUT / f"hero_probs_{N}_{IDX}.pt"
    from data import load_or_make
    X, Y = load_or_make(N, 200, 1000 + N, ROOT / "data").tensors
    x, y = X[IDX], Y[IDX]
    if cache.exists():
        return x.numpy(), y.numpy(), torch.load(cache).numpy()
    from train import load_lit
    m = load_lit(str(CKPT)).cuda().eval().model
    with torch.no_grad():
        logits, _ = m(x[None].cuda(), n_passes=PASSES, return_all=True)
    probs = torch.sigmoid(logits[0].float()).cpu()
    torch.save(probs, cache)
    return x.numpy(), y.numpy(), probs.numpy()


def box(ax, x0, y0, w, h, fc, ec, lw=1.5):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=lw, zorder=2))


def arrow(ax, a, b, color=GRAY_EDGE, lw=2.0, rad=0.0, ms=16):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=3, shrinkA=0, shrinkB=0, clip_on=False))


def mark_ends(ax, x, ms=15):
    """Start (green) and goal (red) are single cells: draw them as large dots so they are visible."""
    for ch, col in ((4, GREEN), (5, GOAL)):
        i, j = np.argwhere(x[:, :, ch] > 0.5)[0]
        ax.plot(2 * j + 1, 2 * i + 1, "o", ms=ms, mfc=col, mec="white", mew=2.2, zorder=6)


def pred_image(x, y, p, p_now=None):
    """Prediction colouring. Deep colours: the prediction p (updated every 10 passes) - a cell is filled
    when the model predicts it is on the path (p > 0.5), green if it really is on the path, blue if not.
    Faint blue underneath: the prediction p_now of the current pass, so the maze changes calmly in between."""
    n = x.shape[0]
    wall, open_ = np.array([25, 25, 25.]), np.array([250, 250, 250.])
    green, blue, faint = np.array([0, 138, 23.]), np.array([37, 125, 224.]), np.array([190, 216, 246.])
    img = np.tile(wall, (2 * n + 1, 2 * n + 1, 1))
    q_now = p if p_now is None else p_now

    def col(q, qn, on):
        if q > 0.5:
            return green if on else blue
        return faint if qn > 0.5 else open_

    for i in range(n):
        for j in range(n):
            ci, cj = 2 * i + 1, 2 * j + 1
            img[ci, cj] = col(p[i, j], q_now[i, j], y[i, j] > 0.5)
            if j + 1 < n and x[i, j, 1] < 0.5:
                img[ci, cj + 1] = col(min(p[i, j], p[i, j + 1]), min(q_now[i, j], q_now[i, j + 1]),
                                      y[i, j] > 0.5 and y[i, j + 1] > 0.5)
            if i + 1 < n and x[i, j, 2] < 0.5:
                img[ci + 1, cj] = col(min(p[i, j], p[i + 1, j]), min(q_now[i, j], q_now[i + 1, j]),
                                      y[i, j] > 0.5 and y[i + 1, j] > 0.5)
    return img / 255.0


def true_path(x, y):
    """Cells of the target path in order from start to goal (the path is a simple chain)."""
    dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # N, E, S, W (wall channels 0-3)
    cur = tuple(np.argwhere(x[:, :, 4] > 0.5)[0])
    order, prev = [cur], None
    while x[cur][5] < 0.5:
        for d, (di, dj) in enumerate(dirs):
            nb = (cur[0] + di, cur[1] + dj)
            if x[cur][d] < 0.5 and nb != prev and 0 <= nb[0] < len(y) and 0 <= nb[1] < len(y) and y[nb] > 0.5:
                prev, cur = cur, nb
                break
        order.append(cur)
    return np.array(order)


LOOP_NEURONS = [(3.65 + k * 0.54, 3.38) for k in range(6)]                 # inside the core, left -> right
LOOP_ARC = [(5.0 + 1.4 * np.cos(a), 4.3 + 1.05 * np.sin(a)) for a in np.linspace(0, np.pi, 12)]  # over the top
LOOP = LOOP_NEURONS + LOOP_ARC   # closed loop: through the neurons, then back over the top


def draw_loop(ax, phase):
    """A pulse travels once around the loop per pass (phase in [0, 1)), lighting up the core's neurons."""
    n = len(LOOP)
    head = phase * n
    def glow(k):
        d = (head - k) % n
        return max(0.0, 1 - d / 4.5)
    arc = np.array(LOOP_ARC)
    ax.plot(arc[:, 0], arc[:, 1], color=BLUE, lw=1.5, alpha=0.35, zorder=2)
    ax.add_patch(FancyArrowPatch(tuple(arc[-2]), (3.6, 4.32), arrowstyle="-|>", mutation_scale=18, color=BLUE,
                                 lw=1.5, alpha=0.6, zorder=2, shrinkA=0, shrinkB=0))
    for k, (cx, cy) in enumerate(LOOP_ARC):
        g = glow(len(LOOP_NEURONS) + k)
        ax.plot(cx, cy, "o", ms=6 + 6 * g, mfc=BLUE, mec="white", mew=1, alpha=0.3 + 0.7 * g, zorder=3)
    for k, (cx, cy) in enumerate(LOOP_NEURONS):
        g = glow(k)
        fill = (1 - g) * np.array([1.0, 1.0, 1.0]) + g * np.array([0x25, 0x7d, 0xe0]) / 255
        ax.plot(cx, cy, "o", ms=17, mfc=fill, mec=BLUE, mew=1.6, zorder=3)
    for a, b in zip(LOOP_NEURONS[:-1], LOOP_NEURONS[1:]):
        ax.plot([a[0] + 0.12, b[0] - 0.12], [a[1], b[1]], color=BLUE, lw=1, alpha=0.4, zorder=2)


def frame(x, y, p, t, phase=0.0, out_img=None):
    fig = plt.figure(figsize=(16, 6.6), dpi=90, facecolor="white")
    plt.rcParams["font.family"] = "DejaVu Sans"

    # input: small, it is only context
    ax_in = fig.add_axes([0.01, 0.27, 0.17, 0.44])
    ax_in.imshow(maze_image(x), interpolation="nearest")
    ax_in.axis("off")
    mark_ends(ax_in, x, ms=10)
    fig.text(0.095, 0.83, "Input: a 33×33 maze", ha="center", fontsize=14, color=TEXT, weight="bold")
    fig.text(0.095, 0.805, "larger than any training maze\n(trained on 5×5 – 12×12)", ha="center", va="top",
             fontsize=10.5, color=TEXT_2)

    # output: large
    ax_out = fig.add_axes([0.615, 0.075, 0.375, 0.76])
    ax_out.imshow(pred_image(x, y, p) if out_img is None else out_img, interpolation="nearest")
    ax_out.axis("off")
    path = true_path(x, y)
    ax_out.plot(2 * path[:, 1] + 1, 2 * path[:, 0] + 1, color=GREEN, lw=1.4, alpha=0.9, zorder=4,
                solid_capstyle="round", solid_joinstyle="round")
    # arrowheads along the true path, pointing from start to goal
    for k in range(12, len(path) - 6, 24):
        (i0, j0), (i1, j1) = path[k], path[k + 1]
        ax_out.annotate("", xy=(2 * j1 + 1, 2 * i1 + 1), xytext=(2 * j0 + 1, 2 * i0 + 1), zorder=5,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", color="#004d0c", lw=0,
                                        alpha=0.95, shrinkA=0, shrinkB=0, mutation_scale=17))
    mark_ends(ax_out, x)
    wrong = int(((p > 0.5) != (y > 0.5)).sum())
    fig.text(0.8025, 0.915, f"Output after pass {t}", ha="center", fontsize=18, color=TEXT, weight="bold")
    status = "solved: every cell correct" if wrong == 0 else f"{wrong} cells wrong"
    fig.text(0.8025, 0.865, status, ha="center", fontsize=13,
             color=GREEN if wrong == 0 else TEXT_2, weight="bold" if wrong == 0 else "normal")

    ax = fig.add_axes([0.2, 0.05, 0.4, 0.9])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    box(ax, 0.35, 2.3, 1.5, 1.6, GRAY_BOX, GRAY_EDGE)
    ax.text(1.1, 3.1, "prelude", ha="center", va="center", fontsize=13, color=TEXT)
    box(ax, 3.0, 1.9, 4.0, 2.4, BLUE_LIGHT, BLUE, lw=2.5)
    ax.text(5.0, 4.0, "core (shared weights)", ha="center", va="center", fontsize=12, color=TEXT)
    ax.text(5.0, 2.68, f"pass {t}", ha="center", va="center", fontsize=28, color=BLUE, weight="bold",
            family="DejaVu Sans Mono")
    ax.text(5.0, 2.12, f"(trained with {TRAINED} passes)", ha="center", va="center", fontsize=10.5,
            color=TEXT_2 if t <= TRAINED else BLUE, weight="normal" if t <= TRAINED else "bold")
    box(ax, 8.15, 2.3, 1.5, 1.6, GRAY_BOX, GRAY_EDGE)
    ax.text(8.9, 3.1, "coda", ha="center", va="center", fontsize=13, color=TEXT)
    arrow(ax, (-0.25, 3.1), (0.35, 3.1))
    arrow(ax, (1.85, 3.1), (3.0, 3.1))
    arrow(ax, (7.0, 3.1), (8.15, 3.1))
    arrow(ax, (9.65, 3.1), (10.3, 3.1))
    draw_loop(ax, phase)
    ax.text(5.0, 5.75, "loop: same weights every pass", ha="center", va="center", fontsize=12, color=BLUE)
    arrow(ax, (1.1, 2.3), (3.6, 1.9), color=GRAY_EDGE, lw=1.6, rad=0.35, ms=13)
    ax.text(2.2, 1.0, "maze fed back in\nat every pass", ha="center", va="center", fontsize=10.5, color=TEXT_2)
    ax.text(5.0, 0.3, "0.88M parameters, reused at every pass", ha="center", va="center", fontsize=12,
            color=TEXT)

    fig.text(0.05, 0.215, "●", color=GREEN, fontsize=15, ha="center", va="center")
    fig.text(0.06, 0.215, "start", color=TEXT_2, fontsize=11, va="center")
    fig.text(0.115, 0.215, "●", color=GOAL, fontsize=15, ha="center", va="center")
    fig.text(0.125, 0.215, "goal", color=TEXT_2, fontsize=11, va="center")

    # legend under the output
    lx, ly = 0.615, 0.03
    fig.patches.append(plt.Rectangle((lx, ly), 0.012, 0.025, transform=fig.transFigure, fc=GREEN, ec="none"))
    fig.text(lx + 0.017, ly + 0.003, "predicted, on the path", color=TEXT_2, fontsize=11)
    fig.patches.append(plt.Rectangle((lx + 0.135, ly), 0.012, 0.025, transform=fig.transFigure, fc=BLUE, ec="none"))
    fig.text(lx + 0.152, ly + 0.003, "predicted, wrong", color=TEXT_2, fontsize=11)
    fig.lines.append(plt.Line2D([lx + 0.245, lx + 0.265], [ly + 0.012] * 2, transform=fig.transFigure, color=GREEN,
                                lw=1.4, alpha=0.9))
    fig.text(lx + 0.27, ly + 0.003, "true path", color=TEXT_2, fontsize=11)

    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


def main():
    x, y, probs = get_probs()
    first = int(np.argmax([((p > 0.5) == (y > 0.5)).all() for p in probs])) + 1
    print(f"maze {IDX}: path {int(y.sum())} cells, first solved at pass {first}")
    # Every pass takes the same time (K sub-frames). The counter and the deep-coloured prediction update
    # every EVERY passes; the faint blue layer shows the current pass. The pulse goes around the loop once
    # per EVERY passes.
    K, EVERY = 6, 10
    frames, dur, still30 = [], [], None
    for t in range(1, PASSES + 1):
        shown = max(1, EVERY * (t // EVERY))
        out_img = pred_image(x, y, probs[shown - 1], probs[t - 1])
        for k in range(K):
            phase = (((t - 1) % EVERY) * K + k) / (EVERY * K)
            frames.append(frame(x, y, probs[shown - 1], shown, phase=phase, out_img=out_img))
            dur.append(20)
            if t == TRAINED and k == 0:
                dur[-1] = 1200      # hold when the counter reaches the training budget
                still30 = frames[-1]
    dur[-1] = 2500                  # hold the solved end state
    still30.save(OUT / "hero_still_pass30.png")
    frames[-1].save(OUT / "hero_still.png")
    frames[0].save(OUT / "hero.gif", save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print("wrote", OUT / "hero.gif")


if __name__ == "__main__":
    main()
