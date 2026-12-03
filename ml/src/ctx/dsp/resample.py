"""Fixed-grid resampling and windowing, identical in Python and Swift (docs/PLAN.md, section 5).

Linear interpolation per timestamp, with no antialias filter (so the port to Swift is trivial).
"""

from __future__ import annotations

import numpy as np


def resample_grid(t: np.ndarray, values: np.ndarray, hz: float, t0: float | None = None,
                  t1: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Interpolates `values` [N, k] onto a uniform grid of `hz`. Returns (t_grid, v_grid)."""
    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    a = t[0] if t0 is None else t0
    b = t[-1] if t1 is None else t1
    n = max(int(np.floor((b - a) * hz)) + 1, 1)
    grid = a + np.arange(n) / hz
    out = np.stack([np.interp(grid, t, values[:, j]) for j in range(values.shape[1])], axis=-1)
    return grid, out


def window_indices(n: int, win: int, hop: int) -> list[tuple[int, int]]:
    """(start, end) indices of windows of length `win` every `hop` samples, without exceeding `n`."""
    if n < win:
        return []
    return [(s, s + win) for s in range(0, n - win + 1, hop)]


def sliding_windows(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Turns [T, C] into [n_windows, win, C]."""
    idx = window_indices(len(x), win, hop)
    if not idx:
        return np.empty((0, win, x.shape[1] if x.ndim > 1 else 1), dtype=x.dtype)
    return np.stack([x[s:e] for s, e in idx], axis=0)
