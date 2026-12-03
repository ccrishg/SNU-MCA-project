"""Feature extraction shared by training and the app (docs/PLAN.md, section 5).

This is the single source of truth. The Swift port in ContextCore must reproduce these outputs
on the golden fixtures (tolerance 1e-4).

Activity window: 5 s at 50 Hz (250 samples) of total acceleration `a` [T,3] and gyroscope `w` [T,3].
    g_hat = mean(a) / |mean(a)|            (window-local gravity direction)
    channels (6, each length T):
        |a|, a_v = a·g_hat, a_h = |a - a_v g_hat|, |w|, w_v = w·g_hat, w_h = |w - w_v g_hat|
    output tensor [6, T]  (C, T), the model's input layout.

Place window: 10 s at 10 Hz (100 samples) of (B_v, B_h, |B|) already computed by ctx.dsp.magnetic.
    output tensor [3, T].
"""

from __future__ import annotations

import numpy as np

ACTIVITY_WIN = 250   # 5 s @ 50 Hz
PLACE_WIN = 100      # 10 s @ 10 Hz


def _unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, eps)


def activity_features(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """a, w: [T,3] in the common convention. Returns [6, T] float64."""
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if a.shape != w.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"a and w must both be [T,3]; got {a.shape} and {w.shape}")
    g_hat = _unit(a.mean(axis=0))
    a_mag = np.linalg.norm(a, axis=1)
    a_v = a @ g_hat
    a_h = np.linalg.norm(a - np.outer(a_v, g_hat), axis=1)
    w_mag = np.linalg.norm(w, axis=1)
    w_v = w @ g_hat
    w_h = np.linalg.norm(w - np.outer(w_v, g_hat), axis=1)
    return np.stack([a_mag, a_v, a_h, w_mag, w_v, w_h], axis=0)


def place_features(bvh: np.ndarray) -> np.ndarray:
    """bvh: [T,3] columns (B_v, B_h, |B|). Returns [3, T] float64 (channel-first)."""
    bvh = np.asarray(bvh, dtype=np.float64)
    if bvh.ndim != 2 or bvh.shape[1] != 3:
        raise ValueError(f"place features expect [T,3]; got {bvh.shape}")
    return bvh.T.copy()
