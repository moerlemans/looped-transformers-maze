"""Losses, metrics, and visualisation helpers."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Losses and metrics
# ---------------------------------------------------------------------------


def pixel_ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-cell binary cross-entropy (cell on path or not)."""
    return F.binary_cross_entropy_with_logits(logits.float(), y.float())


@torch.no_grad()
def maze_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """
    logits, y: [..., n, n]. Returns per-maze tensors (shape [...]):
      exact    = 1 if every cell is classified correctly (the metric that matters)
      cell_acc = fraction of correct cells (misleading on its own: "no path anywhere" is ~80% correct)
    """
    correct = (logits > 0) == y.bool()
    return {
        "exact": correct.flatten(-2).all(-1).float(),
        "cell_acc": correct.flatten(-2).float().mean(-1),
    }


def progressive_loss(
    model, x: torch.Tensor, y: torch.Tensor, max_passes: int, alpha: float,
    full_grad_passes: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Bansal et al. (2022), "End-to-end algorithm synthesis with recurrent networks".

        loss = (1 - alpha) * CE(after max_passes)  +  alpha * CE(after n + k passes)

    For the progressive term: run n ~ U{0..max_passes-1} passes WITHOUT gradients, then
    k ~ U{1..max_passes-n} passes WITH gradients. The model therefore has to make progress
    from whatever intermediate state it is in, instead of learning to "count to max_passes".
    This is also a cheap form of truncated backprop through the loop.

    full_grad_passes: truncated backprop for the full term. The first max_passes - full_grad_passes
    passes run without gradients, only the last full_grad_passes are backpropagated through
    (None = all passes). Limits how many core Jacobians the gradient is multiplied through.

    Returns the weighted total loss and the unweighted parts {"full": ..., "prog": ...}
    (a part is absent when its weight is 0), for logging.
    """
    n = x.shape[1]
    e, ctx = model.encode(x)
    loss = torch.zeros((), device=x.device)
    parts: dict[str, torch.Tensor] = {}

    if alpha < 1:
        n_nograd = 0 if full_grad_passes is None else max(0, max_passes - full_grad_passes)
        h = torch.zeros_like(e)
        with torch.no_grad():
            for t in range(n_nograd):
                h = model.step(e, h, ctx, t)
        h = h.detach()
        for t in range(n_nograd, max_passes):
            h = model.step(e, h, ctx, t)
        parts["full"] = pixel_ce(model.decode(h, ctx, n), y)
        loss = loss + (1 - alpha) * parts["full"]

    if alpha > 0:
        n_free = random.randint(0, max_passes - 1)
        k = random.randint(1, max_passes - n_free)
        h = torch.zeros_like(e)
        with torch.no_grad():
            for t in range(n_free):
                h = model.step(e, h, ctx, t)
        h = h.detach()
        for t in range(n_free, n_free + k):
            h = model.step(e, h, ctx, t)
        parts["prog"] = pixel_ce(model.decode(h, ctx, n), y)
        loss = loss + alpha * parts["prog"]

    return loss, parts


# ---------------------------------------------------------------------------
# Results I/O and plots
# ---------------------------------------------------------------------------


def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy_vs_passes(
    rows: list[dict], path: str | Path, train_size: int | None = None, train_passes: int | None = None
) -> None:
    """Headline figure: exact-match accuracy vs passes (one line per maze size) + state change."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({r["size"] for r in rows})
    fig, (ax_acc, ax_delta) = plt.subplots(1, 2, figsize=(11, 4))
    for s in sizes:
        rs = sorted((r for r in rows if r["size"] == s), key=lambda r: r["passes"])
        p = [r["passes"] for r in rs]
        label = f"{s}x{s}" + (" (train)" if s == train_size else "")
        ax_acc.plot(p, [r["exact"] for r in rs], label=label)
        ax_delta.plot(p, [r["delta"] for r in rs], label=label)
    ax_acc.set(xscale="log", xlabel="passes", ylabel="exact-match accuracy", ylim=(0, 1.02),
               title="Mazes solved vs. thinking time")
    ax_delta.set(xscale="log", yscale="log", xlabel="passes", ylabel=r"$\|h_t-h_{t-1}\| / \|h_{t-1}\|$",
                 title="Does the state converge?")
    if train_passes is not None:
        for ax in (ax_acc, ax_delta):
            ax.axvline(train_passes, color="grey", linestyle="--", linewidth=1)
        ax_acc.text(train_passes * 1.05, 0.02, "training budget", color="grey", fontsize=8)
    ax_acc.legend()
    for ax in (ax_acc, ax_delta):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Rendering and the "watch it think" GIF
# ---------------------------------------------------------------------------

WALL = np.array([20, 20, 20], dtype=np.float32)
OPEN = np.array([245, 245, 245], dtype=np.float32)
PATH = np.array([40, 110, 230], dtype=np.float32)
START = np.array([40, 180, 80], dtype=np.float32)
GOAL = np.array([220, 60, 60], dtype=np.float32)


def render_maze(x: np.ndarray, probs: np.ndarray | None = None, scale: int = 8) -> np.ndarray:
    """
    x: [n, n, 6] cell features, probs: [n, n] predicted path probability (or the target).
    Returns an RGB uint8 image of size ((2n+1)*scale, (2n+1)*scale):
    cells sit at odd pixel coordinates, walls/passages in between.
    """
    n = x.shape[0]
    img = np.tile(WALL, (2 * n + 1, 2 * n + 1, 1))
    p = np.zeros((n, n), dtype=np.float32) if probs is None else probs.astype(np.float32)

    def colour(q):
        return (1 - q) * OPEN + q * PATH

    for i in range(n):
        for j in range(n):
            ci, cj = 2 * i + 1, 2 * j + 1
            img[ci, cj] = colour(p[i, j])
            if j + 1 < n and x[i, j, 1] < 0.5:  # no east wall -> open passage
                img[ci, cj + 1] = colour(min(p[i, j], p[i, j + 1]))
            if i + 1 < n and x[i, j, 2] < 0.5:  # no south wall
                img[ci + 1, cj] = colour(min(p[i, j], p[i + 1, j]))
            if x[i, j, 4] > 0.5:
                img[ci, cj] = START
            if x[i, j, 5] > 0.5:
                img[ci, cj] = GOAL
    img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    return img.clip(0, 255).astype(np.uint8)


def make_gif(
    x: torch.Tensor,
    y: torch.Tensor,
    logits_per_pass: torch.Tensor,
    path: str | Path,
    scale: int = 8,
    fps: int = 10,
) -> None:
    """
    One frame per pass: the model's current belief about the path (left) next to the
    true path (right). x: [n, n, 6], y: [n, n], logits_per_pass: [P, n, n].
    """
    from PIL import Image, ImageDraw

    x_np, y_np = x.cpu().numpy(), y.cpu().numpy()
    probs = torch.sigmoid(logits_per_pass.float()).cpu().numpy()
    target = render_maze(x_np, y_np, scale)
    banner = 24
    frames = []
    for t, p in enumerate(probs, start=1):
        pred = render_maze(x_np, p, scale)
        solved = bool(((p > 0.5) == (y_np > 0.5)).all())
        h, w, _ = pred.shape
        canvas = np.full((h + banner, 2 * w + scale * 2, 3), 255, dtype=np.uint8)
        canvas[banner:, :w] = pred
        canvas[banner:, w + 2 * scale:] = target
        im = Image.fromarray(canvas)
        ImageDraw.Draw(im).text((4, 6), f"pass {t:3d}" + ("  solved" if solved else ""), fill=(0, 0, 0))
        ImageDraw.Draw(im).text((w + 2 * scale + 4, 6), "target", fill=(0, 0, 0))
        frames.append(im)
    frames += [frames[-1]] * fps  # hold the last frame for a second
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
