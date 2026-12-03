"""Maze generation, solving, and the Lightning data module.

A maze is an n x n grid of cells. Every cell becomes one token with 6 features:
    [wall_N, wall_E, wall_S, wall_W, is_start, is_goal]
The target is a binary n x n mask: 1 for cells on the start -> goal path.

Mazes are "perfect" (generated with a randomised depth-first search), so the
corridors form a spanning tree and there is exactly one path between any two
cells. That makes per-cell cross-entropy a well-posed loss.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Sampler, TensorDataset

N, E, S, W = 0, 1, 2, 3
DIRS = {N: (-1, 0), E: (0, 1), S: (1, 0), W: (0, -1)}
OPPOSITE = {N: S, E: W, S: N, W: E}
N_FEATURES = 6


def generate_maze(n: int, rng: np.random.Generator) -> np.ndarray:
    """Randomised DFS (recursive backtracker). Returns walls[n, n, 4], True = wall."""
    walls = np.ones((n, n, 4), dtype=bool)
    visited = np.zeros((n, n), dtype=bool)
    start = (int(rng.integers(n)), int(rng.integers(n)))
    visited[start] = True
    stack = [start]
    while stack:
        i, j = stack[-1]
        options = [
            (d, i + di, j + dj)
            for d, (di, dj) in DIRS.items()
            if 0 <= i + di < n and 0 <= j + dj < n and not visited[i + di, j + dj]
        ]
        if not options:
            stack.pop()
            continue
        d, ni, nj = options[int(rng.integers(len(options)))]
        walls[i, j, d] = False                 # knock down the wall on both sides
        walls[ni, nj, OPPOSITE[d]] = False
        visited[ni, nj] = True
        stack.append((ni, nj))
    return walls


def solve_maze(walls: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> np.ndarray:
    """Breadth-first search. Returns path[n, n], True for cells on the start -> goal path."""
    n = walls.shape[0]
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == goal:
            break
        i, j = cell
        for d, (di, dj) in DIRS.items():
            nb = (i + di, j + dj)
            if not walls[i, j, d] and nb not in parent:
                parent[nb] = cell
                queue.append(nb)
    path = np.zeros((n, n), dtype=bool)
    cell: tuple[int, int] | None = goal
    while cell is not None:
        path[cell] = True
        cell = parent[cell]
    return path


def maze_distances(walls: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Breadth-first search. Returns dist[n, n]: steps along the corridors from start."""
    n = walls.shape[0]
    dist = np.full((n, n), -1, dtype=np.int64)
    dist[start] = 0
    queue = deque([start])
    while queue:
        i, j = queue.popleft()
        for d, (di, dj) in DIRS.items():
            nb = (i + di, j + dj)
            if not walls[i, j, d] and dist[nb] < 0:
                dist[nb] = dist[i, j] + 1
                queue.append(nb)
    return dist


def make_mazes(n: int, num: int, seed: int, long_frac: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate `num` mazes of size n. Returns x[num, n, n, 6] (float) and y[num, n, n] (float).

    Start and goal are two uniformly random cells, except for a `long_frac` share of the mazes:
    there the goal is drawn uniformly from the 25% of cells farthest (along the corridors) from
    the start, so long paths are well represented in training."""
    rng = np.random.default_rng(seed)
    xs = np.zeros((num, n, n, N_FEATURES), dtype=np.float32)
    ys = np.zeros((num, n, n), dtype=np.float32)
    for k in range(num):
        walls = generate_maze(n, rng)
        if long_frac > 0 and rng.random() < long_frac:
            start = divmod(int(rng.integers(n * n)), n)
            dist = maze_distances(walls, start).ravel()
            far = np.flatnonzero(dist >= np.quantile(dist[dist > 0], 0.75))
            goal = divmod(int(rng.choice(far)), n)
        else:
            a, b = rng.choice(n * n, size=2, replace=False)
            start, goal = divmod(int(a), n), divmod(int(b), n)
        xs[k, :, :, :4] = walls
        xs[k, start[0], start[1], 4] = 1.0
        xs[k, goal[0], goal[1], 5] = 1.0
        ys[k] = solve_maze(walls, start, goal)
    return torch.from_numpy(xs), torch.from_numpy(ys)


def load_or_make(n: int, num: int, seed: int, cache_dir: str | Path, long_frac: float = 0.0) -> TensorDataset:
    """Cache generated mazes on disk so every run (and every model) sees the same data."""
    tag = f"_long{long_frac:g}" if long_frac else ""
    path = Path(cache_dir) / f"mazes_n{n}_num{num}_seed{seed}{tag}.pt"
    if path.exists():
        x, y = torch.load(path)
    else:
        print(f"Generating {num} mazes of size {n}x{n} (seed {seed}) -> {path}")
        x, y = make_mazes(n, num, seed, long_frac)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save((x, y), path)
    return TensorDataset(x, y)


class SameSizeBatchSampler(Sampler[list[int]]):
    """Batches over a ConcatDataset of per-size datasets: every batch holds mazes of ONE size
    (no padding needed), batches of all sizes are shuffled together each epoch."""

    def __init__(self, lengths: list[int], batch_size: int, seed: int = 0):
        self.lengths, self.batch_size, self.seed, self.epoch = lengths, batch_size, seed, 0
        self.offsets = np.cumsum([0] + lengths[:-1])

    def __len__(self) -> int:
        return sum(n // self.batch_size for n in self.lengths)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for off, n in zip(self.offsets, self.lengths):
            perm = rng.permutation(n) + off
            batches += [perm[i:i + self.batch_size].tolist() for i in range(0, n - self.batch_size + 1, self.batch_size)]
        for i in rng.permutation(len(batches)):
            yield batches[i]


class MazeDataModule(L.LightningDataModule):
    """Train on one maze size (train_size) or on several (train_sizes, one size per batch);
    validate on train_size. Larger sizes for extrapolation come from `eval_loader`."""

    # Fixed seed offsets keep train, val and eval sets disjoint and reproducible.
    VAL_OFFSET, EVAL_OFFSET = 1, 1000

    def __init__(
        self,
        train_size: int = 9,
        train_sizes: list[int] | None = None,
        num_train: int = 50_000,
        num_val: int = 1_000,
        batch_size: int = 64,
        num_workers: int = 2,
        cache_dir: str = "data",
        seed: int = 0,
        long_frac: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

    def setup(self, stage: str | None = None):
        h = self.hparams
        if h.train_sizes:
            # num_train mazes in total, split evenly over the sizes.
            per_size = h.num_train // len(h.train_sizes)
            self.train_set = ConcatDataset([load_or_make(n, per_size, h.seed, h.cache_dir, h.long_frac) for n in h.train_sizes])
        else:
            self.train_set = load_or_make(h.train_size, h.num_train, h.seed, h.cache_dir, h.long_frac)
        self.val_set = load_or_make(h.train_size, h.num_val, h.seed + self.VAL_OFFSET, h.cache_dir)

    def _loader(self, ds, shuffle: bool, batch_size: int | None = None) -> DataLoader:
        return DataLoader(
            ds,
            batch_size=batch_size or self.hparams.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=self.hparams.num_workers,
            persistent_workers=self.hparams.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> DataLoader:
        if self.hparams.train_sizes:
            sampler = SameSizeBatchSampler([len(d) for d in self.train_set.datasets], self.hparams.batch_size,
                                           self.hparams.seed)
            return DataLoader(self.train_set, batch_sampler=sampler, num_workers=self.hparams.num_workers,
                              pin_memory=torch.cuda.is_available())
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def eval_loader(self, n: int, num: int, batch_size: int) -> DataLoader:
        ds = load_or_make(n, num, self.hparams.seed + self.EVAL_OFFSET + n, self.hparams.cache_dir)
        return DataLoader(ds, batch_size=batch_size, shuffle=False)


if __name__ == "__main__":
    # Quick look: uv run python data.py
    x, y = make_mazes(9, 1000, seed=0)
    lengths = y.flatten(1).sum(1)
    print(f"x {tuple(x.shape)}  y {tuple(y.shape)}")
    print(f"path length (cells): mean {lengths.mean():.1f}, max {lengths.max():.0f}")
    # Sanity check: a perfect maze on n*n cells has exactly n*n - 1 open passages.
    walls = x[0, :, :, :4]
    open_passages = (walls[:, :, E] == 0).sum() + (walls[:, :, S] == 0).sum()
    print(f"open passages {int(open_passages)} (expected {9 * 9 - 1})")
