"""Yaw-independent magnetic fingerprint (docs/PLAN.md, section 5).

Indoors, iOS estimates yaw from the distorted field itself, so only components that
depend on gravity are used:

- `B_v = B · down`: vertical component (positive in the northern hemisphere, ~+40 µT in Seoul).
- `B_h = sqrt(max(|B|² − B_v², 0))`: magnitude of the horizontal component.
- `|B|`: total magnitude.

`down` is the unit vector pointing to the ground in device axes. On iOS (CoreMotion and Sensor
Logger with "Standardise Units & Frames" disabled) it is `gravity / |gravity|`.
"""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def magnetic_components(b: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Returns an [N, 3] array with columns (B_v, B_h, |B|) in µT."""
    b = np.asarray(b, dtype=np.float64)
    d = unit(down)
    b_abs = np.linalg.norm(b, axis=-1)
    b_v = np.sum(b * d, axis=-1)
    b_h = np.sqrt(np.maximum(b_abs**2 - b_v**2, 0.0))
    return np.stack([b_v, b_h, b_abs], axis=-1)


def interp_columns(t_src: np.ndarray, values: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Column-by-column linear interpolation of `values` [N, k] onto the times `t_dst`."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.interp(t_dst, t_src, values)
    return np.stack([np.interp(t_dst, t_src, values[:, j]) for j in range(values.shape[1])], axis=-1)
