"""Huella magnética independiente del yaw (sección 5 de docs/PLAN.md).

Dentro de un edificio el yaw de iOS se estima con el propio campo distorsionado, así que solo
se usan componentes que dependen de la gravedad:

- `B_v = B · down`: componente vertical (positiva en el hemisferio norte, ~+40 µT en Seúl).
- `B_h = sqrt(max(|B|² − B_v², 0))`: módulo de la componente horizontal.
- `|B|`: módulo total.

`down` es el vector unitario hacia el suelo en ejes del móvil. En iOS (CoreMotion y Sensor Logger
con "Standardise Units & Frames" desactivado) es `gravity / |gravity|`.
"""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def magnetic_components(b: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Devuelve un array [N, 3] con las columnas (B_v, B_h, |B|) en µT."""
    b = np.asarray(b, dtype=np.float64)
    d = unit(down)
    b_abs = np.linalg.norm(b, axis=-1)
    b_v = np.sum(b * d, axis=-1)
    b_h = np.sqrt(np.maximum(b_abs**2 - b_v**2, 0.0))
    return np.stack([b_v, b_h, b_abs], axis=-1)


def interp_columns(t_src: np.ndarray, values: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Interpolación lineal columna a columna de `values` [N, k] a los instantes `t_dst`."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.interp(t_dst, t_src, values)
    return np.stack([np.interp(t_dst, t_src, values[:, j]) for j in range(values.shape[1])], axis=-1)
