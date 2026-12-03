"""Validador de grabaciones de Sensor Logger (T1).

Uso:
    make check-rec F=data/raw/sensorlogger/2026-12-03
    uv run --project ml python -m ctx.io.check_rec <zip|carpeta> [...] [--no-plot]

Por cada grabación informa de:
- ficheros presentes y que falten;
- frecuencia real y huecos de cada sensor;
- el ajuste "Standardise Units & Frames" (debe estar desactivado);
- duración y anotaciones (y si siguen los códigos del protocolo);
- cuál de los dos ficheros de magnetómetro es el calibrado: el que varía menos en |B| al girar;
- si la huella (B_v, B_h, |B|) se mantiene al girar el móvil mientras los ejes del móvil cambian.

También guarda una figura en data/interim/check/<grabación>.png.
Devuelve código de salida 1 si alguna grabación tiene un FALLO.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ctx.dsp.magnetic import interp_columns, magnetic_components
from ctx.io.annotations import parse_annotation
from ctx.io.sensorlogger import Recording, find_recordings, read_recording, sampling_stats
from ctx.paths import interim_dir

REQUIRED = (
    "accelerometer",
    "gravity",
    "gyroscope",
    "orientation",
    "magnetometer",
    "magnetometer_uncal",
    "barometer",
    "metadata",
)
RECOMMENDED = ("annotation", "pedometer", "activity", "accelerometer_uncal", "gyroscope_uncal")
RATE_KEYS = ("accelerometer", "gravity", "gyroscope", "orientation", "magnetometer", "magnetometer_uncal")
ROT_THRESHOLD = 0.5  # rad/s: por encima se considera que el móvil se está girando
MIN_ROT_S = 2.0


@dataclass
class Report:
    name: str
    path: Path
    lines: list[str] = field(default_factory=list)
    fails: list[str] = field(default_factory=list)
    warns: list[str] = field(default_factory=list)
    stats: dict[str, float] = field(default_factory=dict)
    plot: Path | None = None

    def ok(self, msg: str) -> None:
        self.lines.append(f"  OK     {msg}")

    def warn(self, msg: str) -> None:
        self.warns.append(msg)
        self.lines.append(f"  AVISO  {msg}")

    def fail(self, msg: str) -> None:
        self.fails.append(msg)
        self.lines.append(f"  FALLO  {msg}")

    def info(self, msg: str) -> None:
        self.lines.append(f"         {msg}")

    @property
    def verdict(self) -> str:
        if self.fails:
            return "FALLO"
        return "OK con avisos" if self.warns else "OK"


def _mmss(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _check_files(rec: Recording, rep: Report) -> None:
    missing = [k for k in REQUIRED if not rec.has(k) and not (k == "metadata" and rec.metadata)]
    for k in missing:
        rep.fail(f"falta {k} (¿sensor desactivado o 'Uncalibrated Values' apagado?)")
    for k in RECOMMENDED:
        if rec.has(k):
            continue
        present_but_empty = k in rec.files
        if k == "annotation":
            rep.warn("sin anotaciones: las etiquetas saldrán del nombre del fichero y de data/sessions.csv")
        elif present_but_empty:
            rep.info(f"{rec.files[k]} está vacío (normal si no hubo pasos o cambios de actividad)")
        else:
            rep.warn(f"falta {k} (recomendado)")
    if not missing:
        rep.ok(f"ficheros: {', '.join(sorted(rec.files.values()))}")


def _check_metadata(rec: Recording, rep: Report) -> None:
    platform = rec.meta("platform") or "?"
    version = rec.meta("platform version", "platformVersion") or "?"
    app = rec.meta("appVersion", "app version") or "?"
    device = rec.meta("device name") or "?"
    rep.info(f"dispositivo: {device} · {platform} {version} · Sensor Logger {app}")
    if platform not in ("?", "ios"):
        rep.warn(f"plataforma '{platform}': el pipeline espera iOS")
    std = rec.standardisation
    if std is True:
        rep.fail("Standardise Units & Frames está ACTIVADO: hay que desactivarlo y repetir")
    elif std is False:
        rep.ok("Standardise Units & Frames desactivado")
    else:
        rep.warn("Metadata.csv no indica 'standardisation': revisad el ajuste a mano")


def _check_rates(rec: Recording, rep: Report) -> None:
    for key in RATE_KEYS:
        if not rec.has(key):
            continue
        s = sampling_stats(rec.tables[key])
        rep.stats[f"hz_{key}"] = s["hz"]
        msg = f"{key:<19} {s['hz']:6.1f} Hz · {int(s['n'])} muestras · hueco máx {s['max_gap_s']:.2f} s"
        if not np.isfinite(s["hz"]) or s["hz"] < 40:
            rep.fail(msg + " (frecuencia demasiado baja: poned 100 Hz)")
        elif s["hz"] < 80 or s["hz"] > 130:
            rep.warn(msg + " (se esperaban ~100 Hz)")
        elif s["max_gap_s"] > 1.0:
            rep.warn(msg + " (hay pausas: ¿app suspendida en segundo plano?)")
        else:
            rep.ok(msg)
    for key in ("barometer", "pedometer", "activity"):
        if rec.has(key):
            rep.info(f"{key:<19} {len(rec.tables[key])} filas")


def _check_gravity(rec: Recording, rep: Report) -> None:
    if not rec.has("gravity"):
        return
    _, g = rec.vec("gravity")
    gnorm = float(np.median(np.linalg.norm(g, axis=1)))
    rep.stats["gravity_norm"] = gnorm
    if 9.5 <= gnorm <= 10.1:
        rep.ok(f"|gravedad| mediana {gnorm:.2f} m/s²")
    elif 0.9 <= gnorm <= 1.1:
        rep.fail(f"|gravedad| mediana {gnorm:.2f}: parece estar en g, no en m/s²")
    else:
        rep.warn(f"|gravedad| mediana {gnorm:.2f} m/s² (se esperaba ~9,81)")


def _rotation_mask(rec: Recording, t_dst: np.ndarray) -> np.ndarray:
    if not rec.has("gyroscope"):
        return np.zeros_like(t_dst, dtype=bool)
    t_w, w = rec.vec("gyroscope")
    wmag = np.linalg.norm(w, axis=1)
    return np.interp(t_dst, t_w, wmag) > ROT_THRESHOLD


def _in_place_mask(rec: Recording, t_dst: np.ndarray) -> tuple[np.ndarray, str]:
    """Tramos en los que el móvil gira sin desplazarse: anotaciones `rot`, o CAL/PILOT enteros.

    Al andar el campo cambia también porque cambia la posición, así que la invariancia
    solo se puede comprobar girando en un punto fijo.
    """
    ann = rec.annotations
    mask = np.zeros_like(t_dst, dtype=bool)
    if not ann.empty:
        starts = ann["t"].to_numpy()
        ends = np.append(starts[1:], np.inf)
        for t0, t1, text in zip(starts, ends, ann["text"]):
            if parse_annotation(text).activity == "rot":
                mask |= (t_dst >= t0) & (t_dst < t1)
        if mask.any():
            return mask, "tramos 'rot'"
    if rec.name.upper().startswith(("CAL", "PILOT")):
        return np.ones_like(t_dst, dtype=bool), "grabación CAL/PILOT"
    return mask, ""


def _check_magnetic(rec: Recording, rep: Report) -> dict | None:
    if not (rec.has("magnetometer") and rec.has("gravity")):
        return None
    t_m, b = rec.vec("magnetometer")
    t_g, g = rec.vec("gravity")
    down = interp_columns(t_g, g, t_m)
    comps = magnetic_components(b, down)
    b_v, b_h, b_abs = comps.T
    rep.stats.update(b_v=float(np.median(b_v)), b_h=float(np.median(b_h)), b_abs=float(np.median(b_abs)))
    msg = f"campo calibrado: |B| {np.median(b_abs):.1f} µT · B_v {np.median(b_v):.1f} µT · B_h {np.median(b_h):.1f} µT"
    if np.median(b_v) < 0:
        rep.fail(msg + " → B_v negativo: el signo de la gravedad está invertido (¿Standardise activado?)")
    elif not 15 <= np.median(b_abs) <= 150:
        rep.warn(msg + " (|B| fuera de 15–150 µT: ¿imán o MagSafe cerca?)")
    else:
        rep.ok(msg)

    dt = np.median(np.diff(t_m)) if len(t_m) > 1 else 0.01
    # La invariancia y la detección del fichero calibrado solo tienen sentido girando el móvil
    # en un punto fijo (tramos `rot`, o una grabación CAL/PILOT entera). Al andar el campo también
    # cambia porque cambia la posición, así que no sirve. Por eso ambas usan la misma máscara `sel`.
    in_place, why = _in_place_mask(rec, t_m)
    sel = _rotation_mask(rec, t_m) & in_place
    sel_s = float(sel.sum() * dt)
    rep.stats["rotation_s"] = sel_s
    have_rotation = sel_s >= MIN_ROT_S

    if have_rotation:
        axis_std = float(np.mean(np.std(b[sel], axis=0)))
        bv_std, bh_std, babs_std = (float(np.std(c[sel])) for c in (b_v, b_h, b_abs))
        rep.stats.update(axis_std=axis_std, bv_std=bv_std, bh_std=bh_std)
        msg = (
            f"invariancia en {sel_s:.0f} s de giros ({why}): ejes del móvil std {axis_std:.1f} µT → "
            f"B_v {bv_std:.1f} · B_h {bh_std:.1f} · |B| {babs_std:.1f} µT"
        )
        if axis_std > 3.0 and bv_std < 0.35 * axis_std:
            rep.ok(msg)
        elif axis_std <= 3.0:
            rep.warn(msg + " (los giros fueron pequeños: girad el móvil en todos los ejes)")
        else:
            rep.warn(msg + " (la huella cambia demasiado al girar: revisad imanes cerca o la calibración)")
    elif why:
        rep.info(f"sin giros suficientes en {why} ({sel_s:.1f} s): no se comprueba la invariancia")
    else:
        rep.info("sin tramos de giro en un punto fijo (rot, CAL o PILOT): no se comprueba la invariancia")

    if rec.has("magnetometer_uncal"):
        t_u, bu = rec.vec("magnetometer_uncal")
        files = rec.files
        if not have_rotation:
            # Sin giros en un punto fijo, comparar std|B| no distingue calibrado de sin calibrar:
            # ambos varían al moverse. No se emite veredicto (era el falso OK que detectó el review).
            rep.info(
                f"fichero calibrado: no se puede determinar sin giros en un punto fijo "
                f"(presentes {files['magnetometer']} y {files['magnetometer_uncal']}; "
                f"por defecto se usa {files['magnetometer']})"
            )
        else:
            sel_u = _rotation_mask(rec, t_u) & _in_place_mask(rec, t_u)[0]
            std_cal = float(np.std(b_abs[sel]))
            std_unc = float(np.std(np.linalg.norm(bu, axis=1)[sel_u]))
            rep.stats.update(std_abs_cal=std_cal, std_abs_uncal=std_unc)
            if std_cal <= std_unc:
                rep.ok(
                    f"calibrado = {files['magnetometer']} (std|B| al girar {std_cal:.1f} µT frente a "
                    f"{std_unc:.1f} µT en {files['magnetometer_uncal']})"
                )
            else:
                rep.warn(
                    f"{files['magnetometer']} varía más al girar ({std_cal:.1f} µT) que "
                    f"{files['magnetometer_uncal']} ({std_unc:.1f} µT): revisad cuál es el calibrado"
            )
    return {"t": t_m, "b": b, "comps": comps, "sel": sel}


def _check_annotations(rec: Recording, rep: Report) -> None:
    ann = rec.annotations
    if ann.empty:
        return
    unknown = []
    items = []
    for t, text in zip(ann["t"], ann["text"]):
        lab = parse_annotation(text)
        mark = "" if lab.kind in ("state", "discard", "test") else "  ← no reconocida"
        if lab.kind == "unknown":
            unknown.append(text)
        items.append(f"{_mmss(t)} {text}{mark}")
    rep.info(f"anotaciones ({len(items)}):")
    for it in items:
        rep.info(f"  {it}")
    if unknown:
        rep.warn(
            f"{len(unknown)} anotaciones no siguen el formato '<lugar> <actividad> <posición>': "
            f"{unknown}. Se corrigen luego en data/label_fixes.csv"
        )


def _plot(rec: Recording, mag: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, b, comps, rot = mag["t"], mag["b"], mag["comps"], mag["sel"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for j, lab in enumerate("xyz"):
        axes[0].plot(t, b[:, j], lw=0.8, label=f"B{lab} (ejes del móvil)")
    axes[0].set_ylabel("µT")
    axes[0].legend(loc="upper right", fontsize=8)
    for j, lab in enumerate(("B_v", "B_h", "|B|")):
        axes[1].plot(t, comps[:, j], lw=0.9, label=lab)
    axes[1].set_ylabel("µT")
    axes[1].legend(loc="upper right", fontsize=8)
    if rec.has("gyroscope"):
        t_w, w = rec.vec("gyroscope")
        axes[2].plot(t_w, np.linalg.norm(w, axis=1), lw=0.6, color="0.3", label="|ω|")
    axes[2].fill_between(t, 0, rot.astype(float) * ROT_THRESHOLD, color="tab:orange", alpha=0.3, label="giro")
    axes[2].set_ylabel("rad/s")
    axes[2].set_xlabel("s desde el inicio")
    axes[2].legend(loc="upper right", fontsize=8)
    for ta, text in zip(rec.annotations["t"], rec.annotations["text"]):
        for ax in axes:
            ax.axvline(ta, color="0.6", lw=0.6, ls="--")
        axes[0].annotate(text, (ta, 1.0), xycoords=("data", "axes fraction"), rotation=90, fontsize=7, va="top")
    fig.suptitle(f"{rec.name}: campo en ejes del móvil frente a huella independiente del yaw")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def check_recording(path: Path, plot: bool = True, plot_dir: Path | None = None) -> Report:
    rep = Report(name=path.stem if path.is_file() else path.name, path=path)
    try:
        rec = read_recording(path)
    except Exception as exc:  # noqa: BLE001 - se informa al usuario
        rep.fail(f"no se pudo leer: {exc}")
        return rep
    rep.name = rec.name
    rep.info(f"duración: {_mmss(rec.duration_s)} ({rec.duration_s:.0f} s)" if rec.tables else "vacía")
    _check_files(rec, rep)
    _check_metadata(rec, rep)
    _check_rates(rec, rep)
    _check_gravity(rec, rep)
    mag = None
    try:
        mag = _check_magnetic(rec, rep)
    except Exception as exc:  # noqa: BLE001
        rep.fail(f"no se pudo analizar el magnetómetro: {exc}")
    _check_annotations(rec, rep)
    if plot and mag is not None:
        rep.plot = _plot(rec, mag, (plot_dir or interim_dir() / "check") / f"{rec.name}.png")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Valida grabaciones de Sensor Logger")
    ap.add_argument("paths", nargs="+", type=Path, help="zip, carpeta de grabación o carpeta con varias")
    ap.add_argument("--no-plot", action="store_true", help="no generar figuras")
    args = ap.parse_args(argv)

    recordings: list[Path] = []
    for p in args.paths:
        try:
            recordings += find_recordings(p)
        except FileNotFoundError as exc:
            print(f"FALLO  {exc}")
            return 1
    if not recordings:
        print("No se encontraron grabaciones (zips de Sensor Logger) en: " + ", ".join(map(str, args.paths)))
        return 1

    reports = []
    for path in recordings:
        rep = check_recording(path, plot=not args.no_plot)
        reports.append(rep)
        print(f"\n== {rep.name}  ({path})")
        print("\n".join(rep.lines))
        if rep.plot:
            print(f"         figura: {rep.plot}")
        print(f"  => {rep.verdict}")

    print("\nResumen:")
    for rep in reports:
        print(f"  {rep.verdict:<14} {rep.name}")
    return 1 if any(r.fails for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
