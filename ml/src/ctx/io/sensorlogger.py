"""Lector de las exportaciones "CSV in Zip File" de Sensor Logger (iOS).

Una grabación es un zip, o su carpeta descomprimida, con un CSV por sensor:

| Fichero | Contenido (iOS, "Standardise Units & Frames" desactivado) |
|---|---|
| Accelerometer.csv | aceleración SIN gravedad, m/s², convención iOS |
| Gravity.csv | gravedad, m/s², convención iOS (boca arriba: z ≈ −9,81) |
| Gyroscope.csv | velocidad angular, rad/s |
| Magnetometer.csv / MagnetometerUncalibrated.csv | campo magnético, µT |
| Orientation.csv | qx, qy, qz, qw, roll, pitch, yaw (x-north-z-vertical) |
| Barometer.csv | relativeAltitude (m), pressure (hPa) |
| Annotation.csv | text, millisecond_press_duration |
| Metadata.csv | una fila: versión, dispositivo, plataforma, standardisation… |

- Las columnas se leen siempre por nombre, porque el orden cambia entre versiones (z, y, x).
- `time` está en nanosegundos UNIX y cada sensor tiene sus propios timestamps.
- Los tiempos relativos se calculan restando un `t0` entero antes de pasar a float, para no
  perder precisión.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

G0 = 9.80665

KNOWN_BASES = (
    "accelerometer",
    "gravity",
    "gyroscope",
    "orientation",
    "magnetometer",
    "barometer",
    "pedometer",
    "activity",
    "annotation",
    "metadata",
    "compass",
    "location",
    "microphone",
    "battery",
    "brightness",
    "network",
    "headphone",
    "totalacceleration",
)
MOTION_KEYS = ("accelerometer", "gravity", "gyroscope", "orientation", "magnetometer")


def sensor_key(filename: str) -> str | None:
    """`MagnetometerUncalibrated.csv` -> `magnetometer_uncal`; ficheros desconocidos -> None."""
    stem = re.sub(r"[^a-z]", "", Path(filename).stem.lower())
    uncal = "uncalibrated" in stem
    base = stem.replace("uncalibrated", "")
    if base not in KNOWN_BASES:
        return None
    return f"{base}_uncal" if uncal else base


@dataclass
class Recording:
    name: str
    path: Path
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    extra_files: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)

    def has(self, key: str) -> bool:
        df = self.tables.get(key)
        return df is not None and len(df) > 0 and "time" in df.columns

    @property
    def t0_ns(self) -> int:
        starts = [int(self.tables[k]["time"].iloc[0]) for k in MOTION_KEYS if self.has(k)]
        if not starts:
            starts = [int(df["time"].iloc[0]) for k, df in self.tables.items() if self.has(k)]
        if not starts:
            raise ValueError(f"{self.name}: no hay ningún sensor con columna 'time'")
        return min(starts)

    def seconds(self, key: str) -> np.ndarray:
        t = self.tables[key]["time"].to_numpy(np.int64)
        return (t - self.t0_ns).astype(np.float64) / 1e9

    def vec(self, key: str, cols: tuple[str, ...] = ("x", "y", "z")) -> tuple[np.ndarray, np.ndarray]:
        df = self.tables[key]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"{self.name}: {self.files.get(key, key)} no tiene las columnas {missing}")
        return self.seconds(key), df[list(cols)].to_numpy(np.float64)

    @property
    def standardisation(self) -> bool | None:
        for k, v in self.metadata.items():
            if "standardi" in k.lower():
                s = str(v).strip().lower()
                if s in ("true", "1", "yes"):
                    return True
                if s in ("false", "0", "no"):
                    return False
        return None

    def meta(self, *names: str) -> str | None:
        lowered = {k.lower(): v for k, v in self.metadata.items()}
        for n in names:
            if n.lower() in lowered:
                return lowered[n.lower()]
        return None

    @property
    def annotations(self) -> pd.DataFrame:
        """Anotaciones ordenadas, con `t` en segundos desde `t0_ns` y `text`."""
        if not self.has("annotation"):
            return pd.DataFrame({"t": pd.Series(dtype=float), "text": pd.Series(dtype=str)})
        df = self.tables["annotation"]
        text = df["text"] if "text" in df.columns else pd.Series([""] * len(df))
        out = pd.DataFrame({"t": self.seconds("annotation"), "text": text.fillna("").astype(str).str.strip()})
        return out.sort_values("t", kind="stable").reset_index(drop=True)

    @property
    def duration_s(self) -> float:
        ends = [self.seconds(k)[-1] for k in MOTION_KEYS if self.has(k)]
        return float(max(ends)) if ends else 0.0


def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    if not data.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(data))
    df.columns = [str(c).strip() for c in df.columns]
    if "time" in df.columns:
        df["time"] = pd.to_numeric(df["time"], errors="coerce")
        df = df.dropna(subset=["time"])
        df["time"] = df["time"].astype("int64")
        df = df.sort_values("time", kind="stable").drop_duplicates(subset=["time"], keep="first")
        df = df.reset_index(drop=True)
    return df


def _add(rec: Recording, filename: str, data: bytes) -> None:
    key = sensor_key(filename)
    if key is None:
        rec.extra_files.append(filename)
        return
    df = _read_csv_bytes(data)
    rec.files[key] = filename
    if key == "metadata":
        rec.metadata = {str(k).strip(): str(v).strip() for k, v in df.iloc[0].items()} if len(df) else {}
    rec.tables[key] = df


def _is_member(name: str) -> bool:
    base = Path(name).name
    return name.lower().endswith(".csv") and "__macosx" not in name.lower() and not base.startswith("._")


def read_recording(path: str | Path) -> Recording:
    """Lee un zip de Sensor Logger, su carpeta descomprimida o un CSV suelto."""
    path = Path(path)
    name = path.stem if path.is_file() else path.name
    rec = Recording(name=name, path=path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                if _is_member(member):
                    _add(rec, Path(member).name, zf.read(member))
    elif path.is_dir():
        for f in sorted(path.rglob("*.csv")):
            if _is_member(str(f)):
                _add(rec, f.name, f.read_bytes())
    elif path.is_file() and path.suffix.lower() == ".csv":
        _add(rec, path.name, path.read_bytes())
    else:
        raise FileNotFoundError(f"No es un zip, carpeta ni CSV de Sensor Logger: {path}")
    return rec


def find_recordings(path: str | Path) -> list[Path]:
    """Zips y carpetas de grabación dentro de `path` (o el propio `path`)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No existe: {p}")
    if p.is_file():
        return [p]
    top = {sensor_key(f.name) for f in p.glob("*.csv")}
    if top & {"metadata", "accelerometer", "magnetometer", "gravity"}:
        return [p]
    # `shl/` guarda el dataset público SHL (zips enormes que no son grabaciones de Sensor Logger).
    def _skip(f: Path) -> bool:
        return f.name.startswith("._") or "shl" in (part.lower() for part in f.relative_to(p).parts)

    found = sorted(f for f in p.rglob("*.zip") if not _skip(f))
    for meta in sorted(p.rglob("Metadata.csv")):
        if meta.parent != p and meta.parent not in found and not _skip(meta):
            found.append(meta.parent)
    return found


def sampling_stats(df: pd.DataFrame) -> dict[str, float]:
    t = df["time"].to_numpy(np.int64)
    if len(t) < 3:
        return {"n": float(len(t)), "hz": float("nan"), "max_gap_s": float("nan"), "gaps_pct": float("nan")}
    dt = np.diff(t).astype(np.float64) / 1e9
    dt = dt[dt > 0]
    med = float(np.median(dt))
    return {
        "n": float(len(t)),
        "hz": 1.0 / med if med > 0 else float("nan"),
        "max_gap_s": float(dt.max()),
        "gaps_pct": float(100.0 * np.mean(dt > 3 * med)),
    }
