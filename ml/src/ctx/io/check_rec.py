"""Sensor Logger recording validator (T1).

Usage:
    make check-rec F=data/raw/sensorlogger/2026-12-03
    uv run --project ml python -m ctx.io.check_rec <zip|folder> [...] [--no-plot]

For each recording it reports:
- files present and missing;
- actual sampling rate and gaps of each sensor;
- the "Standardise Units & Frames" setting (must be disabled);
- duration and annotations (and whether they follow the protocol codes);
- which of the two magnetometer files is the calibrated one: the one whose |B| varies least when turning;
- whether the fingerprint (B_v, B_h, |B|) stays constant as the phone turns while the device axes change.

It also saves a figure to data/interim/check/<recording>.png.
Returns exit code 1 if any recording has a FAIL.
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
ROT_THRESHOLD = 0.5  # rad/s: above this the phone is considered to be turning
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
        self.lines.append(f"  WARN   {msg}")

    def fail(self, msg: str) -> None:
        self.fails.append(msg)
        self.lines.append(f"  FAIL   {msg}")

    def info(self, msg: str) -> None:
        self.lines.append(f"         {msg}")

    @property
    def verdict(self) -> str:
        if self.fails:
            return "FAIL"
        return "OK with warnings" if self.warns else "OK"


def _mmss(t: float) -> str:
    t = max(t, 0.0)
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _check_files(rec: Recording, rep: Report) -> None:
    missing = [k for k in REQUIRED if not rec.has(k) and not (k == "metadata" and rec.metadata)]
    for k in missing:
        rep.fail(f"missing {k} (sensor disabled or 'Uncalibrated Values' turned off?)")
    for k in RECOMMENDED:
        if rec.has(k):
            continue
        present_but_empty = k in rec.files
        if k == "annotation":
            rep.warn("no annotations: labels will come from the file name and data/sessions.csv")
        elif present_but_empty:
            rep.info(f"{rec.files[k]} is empty (normal if there were no steps or activity changes)")
        else:
            rep.warn(f"missing {k} (recommended)")
    if not missing:
        rep.ok(f"files: {', '.join(sorted(rec.files.values()))}")


def _check_metadata(rec: Recording, rep: Report) -> None:
    platform = rec.meta("platform") or "?"
    version = rec.meta("platform version", "platformVersion") or "?"
    app = rec.meta("appVersion", "app version") or "?"
    device = rec.meta("device name") or "?"
    rep.info(f"device: {device} · {platform} {version} · Sensor Logger {app}")
    if platform not in ("?", "ios"):
        rep.warn(f"platform '{platform}': the pipeline expects iOS")
    std = rec.standardisation
    if std is True:
        rep.fail("Standardise Units & Frames is ENABLED: it must be disabled and the recording repeated")
    elif std is False:
        rep.ok("Standardise Units & Frames disabled")
    else:
        rep.warn("Metadata.csv does not report 'standardisation': check the setting by hand")


def _check_rates(rec: Recording, rep: Report) -> None:
    for key in RATE_KEYS:
        if not rec.has(key):
            continue
        s = sampling_stats(rec.tables[key])
        rep.stats[f"hz_{key}"] = s["hz"]
        msg = f"{key:<19} {s['hz']:6.1f} Hz · {int(s['n'])} samples · max gap {s['max_gap_s']:.2f} s"
        if not np.isfinite(s["hz"]) or s["hz"] < 40:
            rep.fail(msg + " (sampling rate too low: set 100 Hz)")
        elif s["hz"] < 80 or s["hz"] > 130:
            rep.warn(msg + " (expected ~100 Hz)")
        elif s["max_gap_s"] > 1.0:
            rep.warn(msg + " (there are pauses: app suspended in the background?)")
        else:
            rep.ok(msg)
    for key in ("barometer", "pedometer", "activity"):
        if rec.has(key):
            rep.info(f"{key:<19} {len(rec.tables[key])} rows")


def _check_gravity(rec: Recording, rep: Report) -> None:
    if not rec.has("gravity"):
        return
    _, g = rec.vec("gravity")
    gnorm = float(np.median(np.linalg.norm(g, axis=1)))
    rep.stats["gravity_norm"] = gnorm
    if 9.5 <= gnorm <= 10.1:
        rep.ok(f"|gravity| median {gnorm:.2f} m/s²")
    elif 0.9 <= gnorm <= 1.1:
        rep.fail(f"|gravity| median {gnorm:.2f}: looks like it is in g, not m/s²")
    else:
        rep.warn(f"|gravity| median {gnorm:.2f} m/s² (expected ~9.81)")


def _rotation_mask(rec: Recording, t_dst: np.ndarray) -> np.ndarray:
    if not rec.has("gyroscope"):
        return np.zeros_like(t_dst, dtype=bool)
    t_w, w = rec.vec("gyroscope")
    wmag = np.linalg.norm(w, axis=1)
    return np.interp(t_dst, t_w, wmag) > ROT_THRESHOLD


def _in_place_mask(rec: Recording, t_dst: np.ndarray) -> tuple[np.ndarray, str]:
    """Segments where the phone turns without moving: `rot` annotations, or whole CAL/PILOT recordings.

    While walking the field also changes because the position changes, so invariance
    can only be checked by turning in a fixed spot.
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
            return mask, "'rot' segments"
    if rec.name.upper().startswith(("CAL", "PILOT")):
        return np.ones_like(t_dst, dtype=bool), "CAL/PILOT recording"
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
    msg = f"calibrated field: |B| {np.median(b_abs):.1f} µT · B_v {np.median(b_v):.1f} µT · B_h {np.median(b_h):.1f} µT"
    if np.median(b_v) < 0:
        rep.fail(msg + " → B_v negative: the sign of gravity is inverted (Standardise enabled?)")
    elif not 15 <= np.median(b_abs) <= 150:
        rep.warn(msg + " (|B| outside 15–150 µT: magnet or MagSafe nearby?)")
    else:
        rep.ok(msg)

    dt = np.median(np.diff(t_m)) if len(t_m) > 1 else 0.01
    # Invariance and detection of the calibrated file only make sense while turning the phone
    # in a fixed spot (`rot` segments, or a whole CAL/PILOT recording). While walking the field
    # also changes because the position changes, so it is no use. That is why both use the same `sel` mask.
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
            f"invariance over {sel_s:.0f} s of turning ({why}): device axes std {axis_std:.1f} µT → "
            f"B_v {bv_std:.1f} · B_h {bh_std:.1f} · |B| {babs_std:.1f} µT"
        )
        if axis_std > 3.0 and bv_std < 0.35 * axis_std:
            rep.ok(msg)
        elif axis_std <= 3.0:
            rep.warn(msg + " (the turns were small: turn the phone on all axes)")
        else:
            rep.warn(msg + " (the fingerprint changes too much when turning: check for nearby magnets or calibration)")
    elif why:
        rep.info(f"not enough turning in {why} ({sel_s:.1f} s): invariance not checked")
    else:
        rep.info("no fixed-spot turning segments (rot, CAL or PILOT): invariance not checked")

    if rec.has("magnetometer_uncal"):
        t_u, bu = rec.vec("magnetometer_uncal")
        files = rec.files
        if not have_rotation:
            # Without fixed-spot turning, comparing std|B| does not tell calibrated from uncalibrated:
            # both vary while moving. No verdict is issued (this was the false OK the review caught).
            rep.info(
                f"calibrated file: cannot be determined without fixed-spot turning "
                f"(present: {files['magnetometer']} and {files['magnetometer_uncal']}; "
                f"defaults to {files['magnetometer']})"
            )
        else:
            sel_u = _rotation_mask(rec, t_u) & _in_place_mask(rec, t_u)[0]
            std_cal = float(np.std(b_abs[sel]))
            std_unc = float(np.std(np.linalg.norm(bu, axis=1)[sel_u]))
            rep.stats.update(std_abs_cal=std_cal, std_abs_uncal=std_unc)
            if std_cal <= std_unc:
                rep.ok(
                    f"calibrated = {files['magnetometer']} (std|B| when turning {std_cal:.1f} µT vs "
                    f"{std_unc:.1f} µT in {files['magnetometer_uncal']})"
                )
            else:
                rep.warn(
                    f"{files['magnetometer']} varies more when turning ({std_cal:.1f} µT) than "
                    f"{files['magnetometer_uncal']} ({std_unc:.1f} µT): check which one is calibrated"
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
        mark = "" if lab.kind in ("state", "discard", "test") else "  ← not recognized"
        if lab.kind == "unknown":
            unknown.append(text)
        items.append(f"{_mmss(t)} {text}{mark}")
    rep.info(f"annotations ({len(items)}):")
    for it in items:
        rep.info(f"  {it}")
    if unknown:
        rep.warn(
            f"{len(unknown)} annotations do not follow the format '<place> <activity> <placement>': "
            f"{unknown}. Fix them later in data/label_fixes.csv"
        )


def _plot(rec: Recording, mag: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, b, comps, rot = mag["t"], mag["b"], mag["comps"], mag["sel"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for j, lab in enumerate("xyz"):
        axes[0].plot(t, b[:, j], lw=0.8, label=f"B{lab} (device axes)")
    axes[0].set_ylabel("µT")
    axes[0].legend(loc="upper right", fontsize=8)
    for j, lab in enumerate(("B_v", "B_h", "|B|")):
        axes[1].plot(t, comps[:, j], lw=0.9, label=lab)
    axes[1].set_ylabel("µT")
    axes[1].legend(loc="upper right", fontsize=8)
    if rec.has("gyroscope"):
        t_w, w = rec.vec("gyroscope")
        axes[2].plot(t_w, np.linalg.norm(w, axis=1), lw=0.6, color="0.3", label="|ω|")
    axes[2].fill_between(t, 0, rot.astype(float) * ROT_THRESHOLD, color="tab:orange", alpha=0.3, label="turning")
    axes[2].set_ylabel("rad/s")
    axes[2].set_xlabel("s from start")
    axes[2].legend(loc="upper right", fontsize=8)
    for ta, text in zip(rec.annotations["t"], rec.annotations["text"]):
        for ax in axes:
            ax.axvline(ta, color="0.6", lw=0.6, ls="--")
        axes[0].annotate(text, (ta, 1.0), xycoords=("data", "axes fraction"), rotation=90, fontsize=7, va="top")
    fig.suptitle(f"{rec.name}: field in device axes vs yaw-independent fingerprint")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def check_recording(path: Path, plot: bool = True, plot_dir: Path | None = None) -> Report:
    rep = Report(name=path.stem if path.is_file() else path.name, path=path)
    try:
        rec = read_recording(path)
    except Exception as exc:  # noqa: BLE001 - reported to the user
        rep.fail(f"could not read: {exc}")
        return rep
    rep.name = rec.name
    rep.info(f"duration: {_mmss(rec.duration_s)} ({rec.duration_s:.0f} s)" if rec.tables else "empty")
    _check_files(rec, rep)
    _check_metadata(rec, rep)
    _check_rates(rec, rep)
    _check_gravity(rec, rep)
    mag = None
    try:
        mag = _check_magnetic(rec, rep)
    except Exception as exc:  # noqa: BLE001
        rep.fail(f"could not analyze the magnetometer: {exc}")
    _check_annotations(rec, rep)
    if plot and mag is not None:
        rep.plot = _plot(rec, mag, (plot_dir or interim_dir() / "check") / f"{rec.name}.png")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validates Sensor Logger recordings")
    ap.add_argument("paths", nargs="+", type=Path, help="zip, recording folder or folder with several")
    ap.add_argument("--no-plot", action="store_true", help="do not generate figures")
    args = ap.parse_args(argv)

    recordings: list[Path] = []
    for p in args.paths:
        try:
            recordings += find_recordings(p)
        except FileNotFoundError as exc:
            print(f"FAIL   {exc}")
            return 1
    if not recordings:
        print("No recordings (Sensor Logger zips) found in: " + ", ".join(map(str, args.paths)))
        return 1

    reports = []
    for path in recordings:
        rep = check_recording(path, plot=not args.no_plot)
        reports.append(rep)
        print(f"\n== {rep.name}  ({path})")
        print("\n".join(rep.lines))
        if rep.plot:
            print(f"         figure: {rep.plot}")
        print(f"  => {rep.verdict}")

    print("\nSummary:")
    for rep in reports:
        print(f"  {rep.verdict:<16} {rep.name}")
    return 1 if any(r.fails for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
