"""Generate golden fixtures so the Swift ContextCore matches the Python pipeline.

Writes small JSON files into ios/ContextCore/Tests/ContextCoreTests/Fixtures/. Each fixture has the
inputs and the expected outputs of one pure function, so the Swift port can assert equality within
tolerance (features 1e-4). Run: make fixtures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ctx.dsp.magnetic import magnetic_components
from ctx.dsp.resample import resample_grid
from ctx.features import activity_features, place_features
from ctx.paths import repo_root

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"


def _round(x) -> list:
    return np.asarray(x, dtype=np.float64).round(9).tolist()


def gen_resample() -> dict:
    rng = np.random.default_rng(1)
    # irregular timestamps (seconds), 3 channels, resample to 50 Hz
    t = np.cumsum(rng.uniform(0.015, 0.025, size=120))
    t = t - t[0]
    vals = np.stack([np.sin(2 * t), np.cos(t), 0.5 * t], axis=-1)
    grid, out = resample_grid(t, vals, hz=50.0)
    return {
        "hz": 50.0,
        "t_in": _round(t),
        "v_in": _round(vals),
        "t_out": _round(grid),
        "v_out": _round(out),
    }


def gen_activity() -> dict:
    rng = np.random.default_rng(2)
    T = 250
    # synthetic: gravity ~ +z plus walking-like oscillation, gyro small
    base_g = np.array([0.3, 0.1, 9.7])
    a = base_g + 0.8 * np.stack(
        [np.sin(2 * np.pi * 1.8 * np.arange(T) / 50 + p) for p in (0.0, 1.0, 2.0)], axis=-1
    ) + rng.normal(0, 0.05, (T, 3))
    w = 0.2 * np.stack(
        [np.sin(2 * np.pi * 1.8 * np.arange(T) / 50 + p) for p in (0.5, 1.5, 2.5)], axis=-1
    )
    feats = activity_features(a, w)
    return {"a": _round(a), "w": _round(w), "features": _round(feats)}


def gen_place() -> dict:
    rng = np.random.default_rng(3)
    T = 100
    # device-axis field rotating, with a fixed world field; down derived from a rotating gravity
    world_b = np.array([0.0, 30.0, -40.0])
    yaw = np.linspace(0, 3 * np.pi, T)
    bx = world_b[0] * np.cos(yaw) - world_b[1] * np.sin(yaw)
    by = world_b[0] * np.sin(yaw) + world_b[1] * np.cos(yaw)
    b = np.stack([bx, by, np.full(T, world_b[2])], axis=-1) + rng.normal(0, 0.1, (T, 3))
    downx = -np.sin(yaw) * 0.0
    down = np.stack([downx, np.zeros(T), -np.ones(T)], axis=-1)  # gravity ~ -z (iOS, face up)
    bvh = magnetic_components(b, down)
    feats = place_features(bvh)
    return {"b": _round(b), "down": _round(down), "bvh": _round(bvh), "features": _round(feats)}


def run() -> list[str]:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    out = {
        "features_resample.json": gen_resample(),
        "features_activity.json": gen_activity(),
        "features_place.json": gen_place(),
    }
    written = []
    for name, data in out.items():
        (FIXTURES / name).write_text(json.dumps(data, indent=0))
        written.append(name)
    return written


def main() -> int:
    written = run()
    print(f"Wrote {len(written)} fixtures to {FIXTURES}:")
    for n in written:
        print(" ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
