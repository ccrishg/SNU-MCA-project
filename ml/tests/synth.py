"""Generador de grabaciones sintéticas con el formato de Sensor Logger (iOS) para los tests."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

G0 = 9.80665
B_WORLD = np.array([0.0, 30.0, -40.0])  # x este, y norte, z arriba: 30 µT al norte, 40 µT hacia abajo
HARD_IRON = np.array([22.0, -15.0, 31.0])  # sesgo del propio móvil, fijo en ejes del móvil
T0_NS = 1_796_284_800_000_000_000


def rotation_device_to_world(yaw: np.ndarray, pitch: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Matrices [n, 3, 3] con la secuencia Z-X'-Y'' (yaw, pitch, roll) de iOS."""
    n = len(yaw)
    z, o = np.zeros(n), np.ones(n)
    cz, sz = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(roll), np.sin(roll)
    rz = np.stack([np.stack([cz, -sz, z], -1), np.stack([sz, cz, z], -1), np.stack([z, z, o], -1)], 1)
    rx = np.stack([np.stack([o, z, z], -1), np.stack([z, cx, -sx], -1), np.stack([z, sx, cx], -1)], 1)
    ry = np.stack([np.stack([cy, z, sy], -1), np.stack([z, o, z], -1), np.stack([-sy, z, cy], -1)], 1)
    return rz @ rx @ ry


def _csv(header: list[str], cols: list[np.ndarray]) -> bytes:
    buf = io.StringIO()
    buf.write(",".join(header) + "\n")
    for row in zip(*cols):
        buf.write(",".join(str(v) for v in row) + "\n")
    return buf.getvalue().encode()


def synthetic_files(
    duration_s: float = 60.0,
    hz: float = 100.0,
    rotate: tuple[float, float] = (15.0, 40.0),
    standardisation: bool = False,
    annotations: list[tuple[float, str]] | None = None,
    seed: int = 0,
) -> dict[str, bytes]:
    rng = np.random.default_rng(seed)
    n = int(duration_s * hz)
    t_s = np.arange(n) / hz
    time = T0_NS + np.round(t_s * 1e9).astype(np.int64)
    phase = np.clip(t_s - rotate[0], 0.0, rotate[1] - rotate[0])
    yaw = 0.3 + 1.3 * phase
    pitch = 0.9 * np.sin(0.9 * phase)
    roll = 0.7 * np.sin(1.7 * phase)
    r = rotation_device_to_world(yaw, pitch, roll)

    g_d = np.einsum("nji,j->ni", r, np.array([0.0, 0.0, -G0]))  # iOS: la gravedad apunta hacia abajo
    b_d = np.einsum("nji,j->ni", r, B_WORLD) + rng.normal(0, 0.3, (n, 3))
    b_u = b_d + HARD_IRON
    acc = rng.normal(0, 0.05, (n, 3))
    gyro = np.stack([np.gradient(pitch, t_s), np.gradient(roll, t_s), np.gradient(yaw, t_s)], -1)
    if standardisation:  # convención Android: aceleración y gravedad con el signo cambiado
        g_d, acc = -g_d, -acc

    se = t_s
    xyz = ["time", "seconds_elapsed", "z", "y", "x"]

    def vec(v: np.ndarray) -> bytes:
        return _csv(xyz, [time, se, v[:, 2], v[:, 1], v[:, 0]])

    files = {
        "Accelerometer.csv": vec(acc),
        "AccelerometerUncalibrated.csv": vec((acc + g_d) / G0),
        "Gravity.csv": vec(g_d),
        "Gyroscope.csv": vec(gyro),
        "GyroscopeUncalibrated.csv": vec(gyro + 0.01),
        "Magnetometer.csv": vec(b_d),
        "MagnetometerUncalibrated.csv": vec(b_u),
        "Orientation.csv": _csv(
            ["time", "seconds_elapsed", "qz", "qy", "qx", "qw", "roll", "pitch", "yaw"],
            [time, se, np.sin(yaw / 2), np.zeros(n), np.zeros(n), np.cos(yaw / 2), roll, pitch, yaw],
        ),
    }
    tb = np.arange(0, duration_s, 1.0)
    files["Barometer.csv"] = _csv(
        ["time", "seconds_elapsed", "relativeAltitude", "pressure"],
        [T0_NS + (tb * 1e9).astype(np.int64), tb, np.zeros(len(tb)), np.full(len(tb), 1012.3)],
    )
    files["Pedometer.csv"] = _csv(["time", "seconds_elapsed", "steps"], [[T0_NS + 5 * 10**9], [5.0], [8]])
    files["Activity.csv"] = _csv(
        ["time", "seconds_elapsed", "activity", "confidence"], [[T0_NS + 2 * 10**9], [2.0], ["stationary"], ["high"]]
    )
    if annotations is None:
        annotations = [(1.0, "out walk hand"), (10.0, "lib rot hand"), (30.0, "lib still hand"), (50.0, "x")]
    if annotations:
        ta = np.array([a[0] for a in annotations])
        files["Annotation.csv"] = _csv(
            ["time", "seconds_elapsed", "text", "millisecond_press_duration"],
            [T0_NS + (ta * 1e9).astype(np.int64), ta, [a[1] for a in annotations], [0] * len(ta)],
        )
    files["Metadata.csv"] = _csv(
        [
            "version",
            "device name",
            "recording time",
            "platform",
            "platform version",
            "appVersion",
            "recording timezone",
            "recording epoch time",
            "standardisation",
        ],
        [[3], ["iPhone A"], ["2026-12-03_08-00-00"], ["ios"], ["27.2.1"], ["1.52.0"], ["Asia/Seoul"],
         [T0_NS // 10**6], [str(standardisation).lower()]],
    )
    return files


def write_recording(path: Path, as_zip: bool = True, **kwargs) -> Path:
    files = synthetic_files(**kwargs)
    if as_zip:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, data in files.items():
                zf.writestr(name, data)
    else:
        path.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (path / name).write_bytes(data)
    return path
