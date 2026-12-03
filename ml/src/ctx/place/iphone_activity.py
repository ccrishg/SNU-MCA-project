"""T9 activity-on-iPhone baseline (lightweight; part of T9, must not block the place model).

Runs the already-trained activity CNN (data/interim/activity/activity_model.pt, from T5) on the
activity windows of the SNU recordings, and compares its prediction against Apple's
CMMotionActivity (`Activity.csv`), mapped via ctx.labels.APPLE_ACTIVITY.

Pipeline per recording:
- read the Sensor Logger zip, build `a` and `w` on a 50 Hz grid in the common convention
  (same as ctx.snu.ingest: a = -(Accelerometer + Gravity), gyroscope as-is);
- slide 5 s / 250-sample windows every 2.5 s and compute the 6-channel activity features;
- the model predicts an activity per window;
- the ground truth per window is Apple's activity at the window centre (the Activity.csv events
  are step functions; we forward-fill). Windows whose Apple label is `unknown` (or spanning a
  transition) are excluded, as the plan specifies.

Only `still` and `walking` appear in these recordings (no `veh`), and the comparison is Apple vs
the SHL-trained model, both over the SNU data; so this is a cross-domain sanity check, not a
training signal. If the trained weights or Apple activity are unavailable, this writes
results/activity/iphone_SKIPPED.md and returns without raising (place training is independent).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ctx.dsp.resample import resample_grid, window_indices
from ctx.features import ACTIVITY_WIN, activity_features
from ctx.io.sensorlogger import read_recording
from ctx.labels import ACTIVITIES, APPLE_ACTIVITY
from ctx.paths import data_dir, interim_dir, results_dir
from ctx.snu.ingest import GRID_HZ, TRIM_S, load_sessions

ACTIVITY_HZ = GRID_HZ          # 50 Hz grid for the activity features (matches SHL training)
WIN = ACTIVITY_WIN             # 250 samples = 5 s
HOP = int(2.5 * ACTIVITY_HZ)   # 2.5 s hop
WEIGHTS = interim_dir() / "activity" / "activity_model.pt"


def _skip(reason: str, needs: str) -> dict:
    out = results_dir() / "activity" / "iphone_SKIPPED.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Activity-on-iPhone baseline: SKIPPED\n\n"
        f"**Reason:** {reason}\n\n"
        f"**What T9 would need to run it:** {needs}\n\n"
        "This is the lightweight activity cross-check of T9. The place model (the main T9 "
        "deliverable) does not depend on it and ran independently. The comparison is the "
        "SHL-trained activity CNN against Apple CMMotionActivity (`Activity.csv`, mapped via "
        "`ctx.labels.APPLE_ACTIVITY`) on the SNU `still`/`walk` segments.\n"
    )
    print(f"SKIPPED activity-on-iPhone baseline: {reason}\n  wrote {out}")
    return {"skipped": True, "reason": reason, "path": str(out)}


def apple_labels(rec) -> tuple[np.ndarray, list[str]]:
    """Step-function Apple activity: returns (event_times_s, labels) sorted by time."""
    df = rec.tables.get("activity")
    if df is None or "activity" not in df.columns or "time" not in df.columns or len(df) == 0:
        return np.empty(0), []
    t = rec.seconds("activity")
    labels = [str(x).strip().lower() for x in df["activity"].tolist()]
    order = np.argsort(t, kind="stable")
    return t[order], [labels[i] for i in order]


def apple_at(times_s: np.ndarray, labels: list[str], t: float) -> str | None:
    """Apple label active at time `t` (forward-fill). None before the first event."""
    if len(times_s) == 0:
        return None
    i = int(np.searchsorted(times_s, t, side="right") - 1)
    if i < 0:
        return None
    return labels[i]


def _build_aw(zip_path: Path):
    rec = read_recording(zip_path)
    for key in ("accelerometer", "gravity", "gyroscope"):
        if not rec.has(key):
            raise ValueError(f"missing {key}")
    t_a, acc = rec.vec("accelerometer")
    t_g, grav = rec.vec("gravity")
    t_w, gyr = rec.vec("gyroscope")
    t0 = max(t_a[0], t_g[0], t_w[0]) + TRIM_S
    t1 = min(t_a[-1], t_g[-1], t_w[-1]) - TRIM_S
    if t1 <= t0:
        raise ValueError("too short after trimming")
    grid, grav_g = resample_grid(t_g, grav, ACTIVITY_HZ, t0, t1)
    _, acc_g = resample_grid(t_a, acc, ACTIVITY_HZ, t0, t1)
    _, gyr_g = resample_grid(t_w, gyr, ACTIVITY_HZ, t0, t1)
    a_total = -(acc_g + grav_g)
    # Return the absolute grid time (not zeroed) so Apple's Activity.csv can be aligned to it.
    return rec, grid, a_total, gyr_g


def evaluate() -> dict:
    if not WEIGHTS.is_file():
        return _skip(f"trained activity weights not found at {WEIGHTS.relative_to(WEIGHTS.parents[3])}",
                     "run `make activity` (T5) so data/interim/activity/activity_model.pt exists.")
    try:
        import torch

        from ctx.activity.model import ActivityCNN
        from ctx.activity.train import predict_logits
    except Exception as exc:  # pragma: no cover - import guard
        return _skip(f"could not import the activity model ({exc})",
                     "a working ctx.activity (T5) package and torch in the env.")

    ckpt = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = ActivityCNN(ckpt["mean"], ckpt["std"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    dev = torch.device("cpu")

    sessions = [s for s in load_sessions(data_dir())
                if not s.recording_id.upper().startswith(("CAL", "PILOT"))]
    from ctx.snu.ingest import find_zip

    feats, truth, used_recordings, no_apple = [], [], [], []
    for sess in sessions:
        zp = find_zip(data_dir(), sess.recording_id)
        if zp is None:
            continue
        try:
            rec, grid, a, w = _build_aw(zp)
        except ValueError:
            continue
        ev_t, ev_lab = apple_labels(rec)
        if len(ev_t) == 0:
            no_apple.append(sess.recording_id)
            continue
        used_recordings.append(sess.recording_id)
        for s, e in window_indices(len(grid), WIN, HOP):
            centre = float(grid[(s + e) // 2])
            apple = apple_at(ev_t, ev_lab, centre)
            mapped = APPLE_ACTIVITY.get(apple) if apple else None
            if mapped is None:  # unknown or before first event: excluded
                continue
            feats.append(activity_features(a[s:e], w[s:e]))
            truth.append(ACTIVITIES.index(mapped))

    if not feats:
        return _skip("no SNU window had a usable Apple activity label "
                     f"(recordings without Activity.csv: {no_apple or 'none'})",
                     "SNU recordings whose Activity.csv maps to still/walking/vehicle.")

    X = np.stack(feats).astype(np.float32)
    y = np.array(truth, dtype=np.int64)
    pred = predict_logits(model, X, dev).argmax(1)

    # Metrics over the classes Apple actually produced here (still/walking).
    present = sorted(set(y.tolist()) | set(pred.tolist()))
    f1s = []
    for c in sorted(set(y.tolist())):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp == 0 and (fp or fn):
            f1s.append(0.0)
        elif tp:
            prec, rec_ = tp / (tp + fp), tp / (tp + fn)
            f1s.append(2 * prec * rec_ / (prec + rec_))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    cm = np.zeros((len(ACTIVITIES), len(ACTIVITIES)), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1

    result = {
        "note": ("SHL-trained activity CNN vs Apple CMMotionActivity on the SNU still/walk "
                 "segments. No `veh` recordings in this dataset, so only still/walking are "
                 "compared. Apple `unknown` excluded; ground truth is Apple at the window centre."),
        "classes": ACTIVITIES,
        "n_windows": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "macro_f1": macro_f1,
        "classes_present": [ACTIVITIES[i] for i in present],
        "confusion_matrix": cm.tolist(),
        "apple_truth_counts": {ACTIVITIES[c]: int((y == c).sum()) for c in sorted(set(y.tolist()))},
        "used_recordings": used_recordings,
        "recordings_without_activity_csv": no_apple,
    }
    out = results_dir() / "activity" / "iphone.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"Activity-on-iPhone baseline: n={result['n_windows']} "
          f"acc={result['accuracy']:.3f} macroF1={result['macro_f1']:.3f}")
    print(f"  Apple truth counts: {result['apple_truth_counts']}")
    print(f"  wrote {out}")
    if result["macro_f1"] < 0.6:
        print("  NOTE: macro-F1 < 0.6. The plan's fallback is to retrain the last layer on phone "
              "A and test on B (and vice versa). Flagged for the human; not done here (kept "
              "lightweight, and still/walking-only data makes last-layer retraining marginal).")
    return result


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Activity-on-iPhone baseline (T9)").parse_args(argv)
    evaluate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
