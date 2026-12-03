"""T4: turn an SHL 2025 archive into cached activity windows (docs/PLAN.md, sections 4 and 5).

SHL stores one `.txt` per channel; each row is a 5 s frame of 500 samples at 100 Hz, with no
timestamps. We stream the seven members we need (Acc_{x,y,z}, Gyr_{x,y,z}, Label) line by line so
a 3.3 GB archive never has to fit in memory, and for each frame we:

- read 500 samples of a = (Acc_x, Acc_y, Acc_z) and w = (Gyr_x, Gyr_y, Gyr_z);
  SHL acceleration already includes gravity, in m/s², and is the reference frame our features are
  computed in, so we keep `a = Acc` as-is (the iOS sign flip only applies to on-device sensors,
  docs/PLAN.md section 5, "Convención de señales");
- decimate 100 Hz -> 50 Hz by taking every other sample (500 -> 250), matching the 50 Hz grid the
  rest of the pipeline uses (no antialias filter, like ctx.dsp.resample);
- take the majority per-sample SHL label of the frame (ctx.labels.SHL_ACTIVITY); frames whose
  majority is Null (0) are dropped;
- keep the raw majority SHL code per frame, in archive order, so T10 can recover the activity
  segmentation and transition statistics.

Vehicle (SHL codes 5 Car, 6 Bus, 7 Train, 8 Subway) is ~160 of ~272 hours and would dominate, so
after reading we subsample it evenly across its four sub-modes down to a target share.

Output: data/interim/shl/<split>_<position>.npz (gitignored) with
    X        float32 [N, 6, 250]  activity features (ctx.features.activity_features)
    a, w     float32 [N, 250, 3]  decimated acceleration and gyroscope (kept for fixtures/debug)
    y        int8    [N]          our 5-class activity index (ctx.labels.ACTIVITIES order)
    shl_code int8    [N]          majority SHL code 1..8 (vehicle sub-mode preserved, for T10)
    order    int32   [N]          original frame index in the archive (segmentation order for T10)

Usage:
    make shl                       # download first if needed
    ~/.local/bin/uv run --project ml --locked python -m ctx.shl.ingest --max-hours 40
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctx.features import activity_features
from ctx.labels import ACTIVITIES, SHL_ACTIVITY
from ctx.paths import interim_dir
from ctx.shl.download import archive_path, looks_complete

FRAME_SAMPLES = 500   # 5 s @ 100 Hz
DECIM = 2             # 100 Hz -> 50 Hz
OUT_SAMPLES = FRAME_SAMPLES // DECIM  # 250
VEHICLE_CODES = (5, 6, 7, 8)  # Car, Bus, Train, Subway
# Default cap on how much of the kept data vehicle may be, so still/walk/run/bike are not drowned.
VEHICLE_SHARE = 0.30
FRAME_SECONDS = FRAME_SAMPLES / 100.0

CHANNELS = ("Acc_x", "Acc_y", "Acc_z", "Gyr_x", "Gyr_y", "Gyr_z", "Label")


def _member(zf: zipfile.ZipFile, position: str, split: str, channel: str) -> str:
    """Resolve the archive path of a channel member, tolerant to the train/<Pos>/ layout."""
    suffix = f"{position}/{channel}.txt"
    for name in zf.namelist():
        if name.endswith(suffix) and not name.endswith("/"):
            return name
    raise FileNotFoundError(f"{suffix} not found in archive (looked under {split}/{position}/)")


def _majority_code(label_row: np.ndarray) -> int:
    """Most frequent per-sample SHL code in a frame (ties broken by the smallest code)."""
    counts = Counter(int(v) for v in label_row)
    best = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
    return best[0]


@dataclass
class Frames:
    a: np.ndarray        # [N, 250, 3]
    w: np.ndarray        # [N, 250, 3]
    shl_code: np.ndarray  # [N] majority SHL code 1..8
    order: np.ndarray    # [N] original frame index


def read_frames(zip_path: Path, position: str, split: str, max_hours: float | None = None,
                max_hours_per_class: float | None = None) -> Frames:
    """Stream the archive and return decimated frames whose majority label is not Null.

    `max_hours` caps the total kept volume (a head cap, in archive order).
    `max_hours_per_class` caps each 5-class activity independently (in archive order within the
    class); this keeps every class represented for a short demo run. The two can combine.
    """
    a_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    code_list: list[int] = []
    order_list: list[int] = []
    kept_seconds = 0.0
    per_class_seconds: dict[str, float] = {name: 0.0 for name in ACTIVITIES}

    with zipfile.ZipFile(zip_path) as zf:
        names = {ch: _member(zf, position, split, ch) for ch in CHANNELS}
        streams = {ch: io.TextIOWrapper(zf.open(names[ch], "r"), encoding="ascii")
                   for ch in CHANNELS}
        try:
            frame_idx = 0
            while True:
                rows = {ch: streams[ch].readline() for ch in CHANNELS}
                if not rows["Label"]:
                    break  # end of archive
                if any(not rows[ch] for ch in CHANNELS):
                    break  # truncated/misaligned member, stop cleanly
                label = np.array(rows["Label"].split(), dtype=np.int16)
                code = _majority_code(label)
                frame_idx_now = frame_idx
                frame_idx += 1
                if code not in SHL_ACTIVITY:  # 0 Null (or unexpected) -> drop
                    continue
                cls = SHL_ACTIVITY[code]
                if (max_hours_per_class is not None
                        and per_class_seconds[cls] >= max_hours_per_class * 3600.0):
                    continue  # this class is already full; keep scanning for the others
                acc = np.stack(
                    [np.array(rows[f"Acc_{ax}"].split(), dtype=np.float64)[::DECIM] for ax in "xyz"],
                    axis=-1)
                gyr = np.stack(
                    [np.array(rows[f"Gyr_{ax}"].split(), dtype=np.float64)[::DECIM] for ax in "xyz"],
                    axis=-1)
                if acc.shape[0] != OUT_SAMPLES or gyr.shape[0] != OUT_SAMPLES:
                    continue  # short/corrupt frame
                a_list.append(acc.astype(np.float32))
                w_list.append(gyr.astype(np.float32))
                code_list.append(code)
                order_list.append(frame_idx_now)
                kept_seconds += FRAME_SECONDS
                per_class_seconds[cls] += FRAME_SECONDS
                if max_hours is not None and kept_seconds >= max_hours * 3600.0:
                    break
                if (max_hours_per_class is not None
                        and all(s >= max_hours_per_class * 3600.0
                                for s in per_class_seconds.values())):
                    break  # every class is full
        finally:
            for s in streams.values():
                s.close()

    if not a_list:
        raise RuntimeError(f"no usable frames read from {zip_path}")
    return Frames(
        a=np.stack(a_list, axis=0),
        w=np.stack(w_list, axis=0),
        shl_code=np.asarray(code_list, dtype=np.int8),
        order=np.asarray(order_list, dtype=np.int32),
    )


def subsample_vehicle(frames: Frames, share: float, seed: int = 0) -> np.ndarray:
    """Return a boolean keep-mask that caps vehicle at `share` of the kept frames, balanced
    across the four sub-modes (Car/Bus/Train/Subway). Non-vehicle frames are always kept."""
    code = frames.shl_code
    is_veh = np.isin(code, VEHICLE_CODES)
    n_nonveh = int((~is_veh).sum())
    # Solve share = v / (n_nonveh + v)  ->  v = share/(1-share) * n_nonveh.
    if share >= 1.0:
        target_veh = int(is_veh.sum())
    else:
        target_veh = int(round(share / (1.0 - share) * n_nonveh))
    target_veh = min(target_veh, int(is_veh.sum()))

    rng = np.random.default_rng(seed)
    keep = ~is_veh  # start by keeping every non-vehicle frame
    available = {c: np.flatnonzero(code == c) for c in VEHICLE_CODES if (code == c).sum() > 0}
    if available and target_veh > 0:
        # Equal split across sub-modes, then redistribute any shortfall from scarce sub-modes to
        # the ones that still have spare frames, so the realized vehicle share stays close to
        # `share` even when a sub-mode (e.g. Bus) is under-represented in the kept window.
        take = {c: 0 for c in available}
        remaining = target_veh
        modes = list(available)
        while remaining > 0 and any(len(available[c]) > take[c] for c in modes):
            hungry = [c for c in modes if len(available[c]) > take[c]]
            per_mode = max(remaining // len(hungry), 1)
            for c in hungry:
                add = min(per_mode, len(available[c]) - take[c], remaining)
                take[c] += add
                remaining -= add
                if remaining <= 0:
                    break
        for c, idx in available.items():
            if take[c]:
                chosen = rng.choice(idx, size=take[c], replace=False)
                keep[chosen] = True
    return keep


def hours_per_class(y: np.ndarray) -> dict[str, float]:
    """Hours per activity class from a 5-class index array (each frame is 5 s)."""
    out = {}
    for i, name in enumerate(ACTIVITIES):
        out[name] = float((y == i).sum()) * FRAME_SECONDS / 3600.0
    return out


def print_hours_table(y: np.ndarray, shl_code: np.ndarray, title: str) -> None:
    hpc = hours_per_class(y)
    print(f"\n{title}: hours per class ({len(y)} frames, {sum(hpc.values()):.1f} h total)")
    print(f"  {'class':<10} {'hours':>8} {'frames':>9}")
    for i, name in enumerate(ACTIVITIES):
        print(f"  {name:<10} {hpc[name]:>8.1f} {int((y == i).sum()):>9}")
    sub = {c: int((shl_code == c).sum()) for c in VEHICLE_CODES}
    names = {5: "Car", 6: "Bus", 7: "Train", 8: "Subway"}
    print("  vehicle sub-modes: " + ", ".join(f"{names[c]}={sub[c]}" for c in VEHICLE_CODES))


def ingest_archive(zip_path: Path, position: str, split: str, max_hours: float | None,
                   vehicle_share: float, seed: int = 0,
                   max_hours_per_class: float | None = None) -> dict:
    """Read, subsample vehicle, build features, and return the arrays to cache."""
    frames = read_frames(zip_path, position, split, max_hours, max_hours_per_class)
    y_all = np.array([ACTIVITIES.index(SHL_ACTIVITY[int(c)]) for c in frames.shl_code],
                     dtype=np.int8)

    print_hours_table(y_all, frames.shl_code, f"{split}/{position} before vehicle subsample")
    keep = subsample_vehicle(frames, vehicle_share, seed=seed)
    a = frames.a[keep]
    w = frames.w[keep]
    y = y_all[keep]
    shl_code = frames.shl_code[keep]
    order = frames.order[keep]
    print_hours_table(y, shl_code, f"{split}/{position} after vehicle subsample")

    # Features: ctx.features.activity_features per frame -> [N, 6, 250].
    X = np.stack([activity_features(a[i], w[i]) for i in range(len(a))], axis=0).astype(np.float32)

    _assert_still_gravity(a, y)

    return {"X": X, "a": a, "w": w, "y": y, "shl_code": shl_code, "order": order}


def _assert_still_gravity(a: np.ndarray, y: np.ndarray) -> None:
    """On `still` frames the total acceleration is dominated by gravity, so |a| ~ 9.8 m/s^2."""
    still = y == ACTIVITIES.index("still")
    if not still.any():
        print("  (no still frames to check |a| ~ 9.8)")
        return
    mag = np.linalg.norm(a[still], axis=-1)  # [n, 250]
    med = float(np.median(mag))
    print(f"  still |a| median = {med:.3f} m/s^2 (expect ~9.8)")
    assert 9.0 < med < 10.6, f"still |a| median {med:.3f} not ~9.8 m/s^2; sign/convention bug?"


def cache_path(split: str, position: str) -> Path:
    d = interim_dir() / "shl"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{split}_{position}.npz"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ingest an SHL 2025 archive into cached windows.")
    p.add_argument("--position", choices=["Hand", "Hips"], default="Hand")
    p.add_argument("--split", choices=["train", "validation"], default="train",
                   help="train (User1) or validation (Users 2,3)")
    p.add_argument("--max-hours", type=float, default=None,
                   help="cap the total kept hours (head cap, archive order)")
    p.add_argument("--max-hours-per-class", type=float, default=None,
                   help="cap each activity class independently (balanced short demo run)")
    p.add_argument("--vehicle-share", type=float, default=VEHICLE_SHARE,
                   help=f"max fraction of kept frames that are vehicle (default {VEHICLE_SHARE})")
    p.add_argument("--seed", type=int, default=0)
    # Tolerate download-only flags (e.g. --validation/--force) shared via `make shl ARGS=...`.
    args, _ = p.parse_known_args(argv)

    key = "Validation" if args.split == "validation" else f"Train_{args.position}"
    zip_path = archive_path(key)
    if not zip_path.is_file():
        print(f"missing {zip_path}; run `make shl` first (and for cross-user, --validation).")
        return 1
    if not looks_complete(key):
        size = zip_path.stat().st_size / 1e9
        print(f"{zip_path.name} looks incomplete ({size:.2f} GB); still downloading? "
              "Skipping; re-run once `make shl` reports it complete.")
        return 1

    pos = "Hand" if args.split == "validation" else args.position
    data = ingest_archive(zip_path, pos, "train" if args.split == "train" else "validation",
                          args.max_hours, args.vehicle_share, seed=args.seed,
                          max_hours_per_class=args.max_hours_per_class)
    out = cache_path(args.split, pos)
    np.savez_compressed(out, **data)
    print(f"\nWrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(data['y'])} frames).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
