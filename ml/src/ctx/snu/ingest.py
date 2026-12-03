"""T8: ingestion and labeling of the SNU recordings.

For each recording in `data/sessions.csv`:
- read the Sensor Logger zip (data/<recording_id>-<utc_date>.zip or data/raw/sensorlogger/**);
- convert to the common convention (plan, section 5): `a = -(Accel + Gravity)`, `down = Gravity/|Gravity|`,
  calibrated magnetic field in µT;
- resample everything to 50 Hz on a common grid;
- compute the yaw-independent place fingerprint: B_v, B_h, |B| (at 10 Hz, per the plan);
- trim `TRIM_S` at the start and end (the user enters/leaves the room);
- write data/interim/snu/windows_place.npz with the place windows [n,3,100] and their
  place/group/phone/visit_id arrays (one group per recording, for leave-one-recording-out);
- write a summary and a PNG timeline per recording, plus a calibration figure, to results/snu/.

Data limits (the 2026-12-03 recordings are the only data; no re-recording):
- one continuous visit per place per phone, so leave-one-recording-out measures mostly
  cross-phone robustness on a fixed room, not cross-visit generalisation (upper bound for T9);
- only 4 of the 5 place classes have data (no `other`); `lecture` has 4 recordings vs 2 each;
- no annotations, so there is no in-recording activity/place timeline to splice into long
  routines; the `routines` for fusion (T10) are the per-recording place sequences themselves.

Labels: the place comes from `room_detail` (there are no annotations). The activity and the phone
placement come from the `notes` column by keywords, as metadata only (no activity model is
trained on this data).
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctx.dsp.magnetic import interp_columns, magnetic_components
from ctx.dsp.resample import resample_grid, sliding_windows
from ctx.io.sensorlogger import read_recording
from ctx.labels import place_from_room
from ctx.paths import data_dir, interim_dir, results_dir

GRID_HZ = 50.0
PLACE_HZ = 10.0
PLACE_WIN_S = 10.0
PLACE_HOP_S = 2.5
TRIM_S = 5.0  # the first and last 5 s are discarded (entering/leaving the room)

# Keyword tables below match the free-text Spanish/English notes written during recording.
ACTIVITY_KEYWORDS = {"sentado": "still", "sitting": "still", "clase sentado": "still",
                     "andando": "walking", "walking": "walking", "caminando": "walking"}
PLACEMENT_KEYWORDS = {"mesa": "table", "mano": "hand", "hand": "hand",
                      "bolsillo": "pocket", "pocket": "pocket"}


def _keyword(notes: str, table: dict[str, str], default: str) -> str:
    low = notes.lower()
    for key, val in table.items():
        if key in low:
            return val
    return default


@dataclass
class Session:
    recording_id: str
    phone: str  # "A" | "B"
    person: str
    place: str
    activity: str
    placement: str
    room_detail: str
    notes: str


def load_sessions(data_root: Path) -> list[Session]:
    path = data_root / "sessions.csv"
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("recording_id"):
                continue
            notes = r.get("notes", "")
            rows.append(
                Session(
                    recording_id=r["recording_id"],
                    phone=r["phone"].strip()[0].upper(),
                    person=r.get("person", ""),
                    place=place_from_room(r.get("room_detail", "")),
                    activity=_keyword(notes, ACTIVITY_KEYWORDS, "unknown"),
                    placement=_keyword(notes, PLACEMENT_KEYWORDS, "unknown"),
                    room_detail=r.get("room_detail", ""),
                    notes=notes,
                )
            )
    return rows


def find_zip(data_root: Path, recording_id: str) -> Path | None:
    candidates = list(data_root.glob(f"{recording_id}-*.zip")) + list(data_root.glob(f"{recording_id}.zip"))
    candidates += list((data_root / "raw" / "sensorlogger").rglob(f"{recording_id}*.zip"))
    # Deterministic: shortest path wins (exact match over a longer-suffixed sibling), then sorted.
    return sorted(candidates, key=lambda p: (len(p.name), str(p)))[0] if candidates else None


@dataclass
class IngestedSession:
    session: Session
    t: np.ndarray          # 50 Hz grid, s
    a: np.ndarray          # [T,3] total acceleration, common convention
    w: np.ndarray          # [T,3] gyroscope
    down: np.ndarray       # [T,3] vector pointing to the ground
    place_t: np.ndarray    # 10 Hz grid
    place_feats: np.ndarray  # [Tp,3] (B_v, B_h, |B|)


def ingest_one(zip_path: Path, session: Session) -> IngestedSession:
    rec = read_recording(zip_path)
    for key in ("accelerometer", "gravity", "gyroscope", "magnetometer"):
        if not rec.has(key):
            raise ValueError(f"{session.recording_id}: missing {key}")
    t_a, acc = rec.vec("accelerometer")
    t_g, grav = rec.vec("gravity")
    t_w, gyr = rec.vec("gyroscope")
    t_m, mag = rec.vec("magnetometer")

    t0 = max(t_a[0], t_g[0], t_w[0], t_m[0]) + TRIM_S
    t1 = min(t_a[-1], t_g[-1], t_w[-1], t_m[-1]) - TRIM_S
    if t1 <= t0:
        raise ValueError(f"{session.recording_id}: recording too short after trimming {TRIM_S}s")

    grid, grav_g = resample_grid(t_g, grav, GRID_HZ, t0, t1)
    _, acc_g = resample_grid(t_a, acc, GRID_HZ, t0, t1)
    _, gyr_g = resample_grid(t_w, gyr, GRID_HZ, t0, t1)
    # Common convention (section 5): total acceleration with iOS->SHL sign; down from gravity.
    a_total = -(acc_g + grav_g)
    norm = np.linalg.norm(grav_g, axis=1, keepdims=True)
    down = grav_g / np.maximum(norm, 1e-9)

    # Place at 10 Hz: yaw-independent features.
    place_t, mag_p = resample_grid(t_m, mag, PLACE_HZ, t0, t1)
    down_p = interp_columns(grid, down, place_t)
    place_feats = magnetic_components(mag_p, down_p)

    return IngestedSession(session, grid - grid[0], a_total, gyr_g, down,
                           place_t - place_t[0], place_feats)


def build_place_windows(sessions: list[IngestedSession]) -> dict[str, np.ndarray]:
    win = int(PLACE_WIN_S * PLACE_HZ)
    hop = int(PLACE_HOP_S * PLACE_HZ)
    X, y, groups, phones, visits = [], [], [], [], []
    for s in sessions:
        wins = sliding_windows(s.place_feats, win, hop)  # [n, win, 3]
        if len(wins) == 0:
            continue
        X.append(wins.transpose(0, 2, 1))  # -> [n, 3, win], the model's format
        y += [s.session.place] * len(wins)
        groups += [s.session.recording_id] * len(wins)
        phones += [s.session.phone] * len(wins)
        visits += [s.session.recording_id] * len(wins)  # one visit == one recording in this dataset
    return {
        "X": np.concatenate(X, axis=0).astype(np.float32) if X else np.empty((0, 3, win), np.float32),
        "place": np.array(y),
        "group": np.array(groups),
        "phone": np.array(phones),
        "visit_id": np.array(visits),
    }


def _timeline_png(s: IngestedSession, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for j, lab in enumerate(("B_v", "B_h", "|B|")):
        axes[0].plot(s.place_t, s.place_feats[:, j], lw=0.8, label=lab)
    axes[0].set_ylabel("µT")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(
        f"{s.session.recording_id}  ·  place={s.session.place}  "
        f"activity={s.session.activity}  placement={s.session.placement}"
    )
    axes[1].plot(s.t, np.linalg.norm(s.a, axis=1), lw=0.5, color="0.3", label="|a|")
    axes[1].plot(s.t, np.linalg.norm(s.w, axis=1), lw=0.5, color="tab:red", label="|ω|")
    axes[1].set_ylabel("m/s² · rad/s")
    axes[1].set_xlabel("s from start (after trimming)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def _calibration_png(s: IngestedSession, out: Path) -> Path:
    """Report figure: while turning on the spot, device-axis field swings but the yaw-invariant
    fingerprint (B_v, B_h, |B|) stays flat. This is the evidence that the place features work."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reconstruct device-axis B at the place grid rate by re-reading would be heavy; instead show
    # the fingerprint and |ω| so the flat region during rotation is visible.
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for j, lab in enumerate(("B_v", "B_h", "|B|")):
        axes[0].plot(s.place_t, s.place_feats[:, j], lw=0.9, label=lab)
    axes[0].set_ylabel("µT")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{s.session.recording_id}: yaw-invariant fingerprint stays flat while turning")
    axes[1].plot(s.t, np.linalg.norm(s.w, axis=1), lw=0.5, color="tab:red", label="|ω| (turning)")
    axes[1].set_ylabel("rad/s")
    axes[1].set_xlabel("s from start (after trimming)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def run(plot: bool = True) -> dict:
    data_root = data_dir()
    sessions = load_sessions(data_root)
    ingested, missing, skipped, calibration = [], [], [], []
    for sess in sessions:
        zp = find_zip(data_root, sess.recording_id)
        # CAL/PILOT are calibration (turning on the spot), not data for any place.
        if sess.recording_id.upper().startswith(("CAL", "PILOT")):
            skipped.append(sess.recording_id)
            if zp is not None:
                try:
                    calibration.append(ingest_one(zp, sess))
                except ValueError:
                    pass
            continue
        if zp is None:
            missing.append(sess.recording_id)
            continue
        ingested.append(ingest_one(zp, sess))

    out_dir = interim_dir() / "snu"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = results_dir() / "snu"
    summary = []
    for s in ingested:
        if plot:
            _timeline_png(s, png_dir / f"{s.session.recording_id}.png")
        summary.append(
            {
                "recording_id": s.session.recording_id,
                "phone": s.session.phone,
                "place": s.session.place,
                "activity": s.session.activity,
                "placement": s.session.placement,
                "dur_s": round(float(s.t[-1]), 1),
                "b_v": round(float(np.median(s.place_feats[:, 0])), 1),
                "b_h": round(float(np.median(s.place_feats[:, 1])), 1),
                "b_abs": round(float(np.median(s.place_feats[:, 2])), 1),
            }
        )

    if plot:
        for c in calibration:
            _calibration_png(c, png_dir / f"calibration_{c.session.recording_id}.png")

    windows = build_place_windows(ingested)
    np.savez_compressed(out_dir / "windows_place.npz", **windows)

    png_dir.mkdir(parents=True, exist_ok=True)
    with (png_dir / "sessions_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["recording_id"])
        w.writeheader()
        w.writerows(summary)

    return {"ingested": len(ingested), "missing": missing, "skipped": skipped,
            "windows": len(windows["place"]), "summary": summary,
            "classes": sorted(set(windows["place"].tolist()))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingestion of the SNU recordings (T8)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)
    res = run(plot=not args.no_plot)
    print(f"Ingested recordings: {res['ingested']}  ·  place windows: {res['windows']}")
    if res.get("skipped"):
        print("Calibration (not a place, skipped):", ", ".join(res["skipped"]))
    if res["missing"]:
        print("MISSING zips for:", ", ".join(res["missing"]))
    print("Place classes present:", ", ".join(res["classes"]))
    print(f"\n{'recording_id':<26}{'place':<11}{'activ.':<9}{'plcmt':<8}{'dur':>6}{'B_v':>7}{'B_h':>7}{'|B|':>7}")
    for r in res["summary"]:
        print(f"{r['recording_id']:<26}{r['place']:<11}{r['activity']:<9}{r['placement']:<8}"
              f"{r['dur_s']:>6.0f}{r['b_v']:>7.1f}{r['b_h']:>7.1f}{r['b_abs']:>7.1f}")
    from collections import Counter
    counts = Counter(
        r["place"] for r in res["summary"] for _ in range(1)
    )
    print("\nRecordings per place:", dict(counts))
    return 0 if res["ingested"] and not res["missing"] else 1


if __name__ == "__main__":
    sys.exit(main())
