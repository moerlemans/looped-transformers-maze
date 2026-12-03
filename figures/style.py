"""Shared colours and maze rendering for the write-up figures."""

import numpy as np

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"        # path / the loop
BLUE_LIGHT = "#dbe9fa"
GRAY_BOX = "#f0f0f0"
GRAY_EDGE = "#9c9c9c"
ORANGE = "#f47230"      # gradient
START = "#008a17"
GOAL = "#ec4647"

_WALL = np.array([25, 25, 25], np.float32)
_OPEN = np.array([250, 250, 250], np.float32)
_PATH = np.array([0x25, 0x7d, 0xe0], np.float32)
_START = np.array([0x00, 0x8a, 0x17], np.float32)
_GOAL = np.array([0xec, 0x46, 0x47], np.float32)


def maze_image(x: np.ndarray, probs: np.ndarray | None = None) -> np.ndarray:
    """x: [n, n, 6] cell features (walls N/E/S/W, start, goal); probs: [n, n] path probability.
    Returns an RGB float image in [0, 1] of size (2n+1, 2n+1): cells at odd coordinates."""
    n = x.shape[0]
    img = np.tile(_WALL, (2 * n + 1, 2 * n + 1, 1))
    p = np.zeros((n, n), np.float32) if probs is None else probs.astype(np.float32)
    col = lambda q: (1 - q) * _OPEN + q * _PATH
    for i in range(n):
        for j in range(n):
            ci, cj = 2 * i + 1, 2 * j + 1
            img[ci, cj] = col(p[i, j])
            if j + 1 < n and x[i, j, 1] < 0.5:
                img[ci, cj + 1] = col(min(p[i, j], p[i, j + 1]))
            if i + 1 < n and x[i, j, 2] < 0.5:
                img[ci + 1, cj] = col(min(p[i, j], p[i + 1, j]))
            if x[i, j, 4] > 0.5:
                img[ci, cj] = _START
            if x[i, j, 5] > 0.5:
                img[ci, cj] = _GOAL
    return img / 255.0
