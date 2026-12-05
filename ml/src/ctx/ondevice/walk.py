"""Live metrics of the acceptance walk (T20) from the app's per-hop session CSV.

The app (Lab tab, `SessionLogger.swift`) writes one row every 2.5 s hop with the S0 lookup-table
decision, the S3 HMM decision, the gate output, the mood playing, whether the music changed, and the
ground truth marked by the user. This module computes, on the hops where the ground truth is set:

- accuracy of S0 and S3 (joint state, activity, place);
- spurious switches per hour, same definition as `ctx.fusion.metrics`: a switch with no true context
  change within +/- 30 s. For S0 every change of its per-window state is a switch (the lookup table
  re-selects music each window); for S3 we report both the state-level gated switches (comparable
  with the offline evaluation) and the actual mood changes the user heard;
- detection delay: at each true context change, the time until the system's state matches the new
  truth, censored (failure) at 120 s;
- gaps: hops further apart than 5 s (e.g. sensing suspended with the screen locked).

Standard library only, so it runs without the ML environment:
    python -m ctx.ondevice.walk results/ondevice/session_<device>_<time>.csv [--out file.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

SPURIOUS_WINDOW_S = 30.0   # same as ctx.fusion.metrics
DETECTION_FAIL_S = 120.0   # same as ctx.fusion.metrics
GAP_S = 5.0                # acceptance criterion: no gap longer than 5 s with the screen locked


def load_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["t"] = float(r["t_s"])
        r["s0"] = (r["s0_activity"], r["s0_place"])
        r["s3"] = (r["s3_activity"], r["s3_place"])
        r["truth"] = (r["truth_activity"], r["truth_place"])
        r["should_switch"] = r["should_switch"] == "1"
        r["music_changed"] = r["music_changed"] == "1"
    return sorted(rows, key=lambda r: r["t"])


def _accuracy(rows: list[dict], system: str, part: str) -> float | None:
    idx = {"joint": None, "activity": 0, "place": 1}[part]
    hits = n = 0
    for r in rows:
        truth = r["truth"]
        if idx is None:
            if not (truth[0] and truth[1]):
                continue
            ok = r[system] == truth
        else:
            if not truth[idx]:
                continue
            ok = r[system][idx] == truth[idx]
        n += 1
        hits += ok
    return hits / n if n else None


def truth_change_times(rows: list[dict]) -> list[float]:
    """Times where the (fully specified) ground-truth joint state changes."""
    times, prev = [], None
    for r in rows:
        truth = r["truth"]
        if not (truth[0] and truth[1]):
            continue
        if prev is not None and truth != prev:
            times.append(r["t"])
        prev = truth
    return times


def s0_switch_times(rows: list[dict]) -> list[float]:
    return [b["t"] for a, b in zip(rows, rows[1:]) if b["s0"] != a["s0"]]


def s3_gated_switch_times(rows: list[dict]) -> list[float]:
    """Gate fires that move to a state other than the one playing (first lock-on not counted)."""
    times, playing = [], None
    for r in rows:
        if r["should_switch"] and r["s3"] != playing:
            if playing is not None:
                times.append(r["t"])
            playing = r["s3"]
    return times


def spurious_per_hour(switch_times: list[float], changes: list[float], hours: float) -> float | None:
    if hours <= 0:
        return None
    spurious = sum(1 for t in switch_times
                   if not any(abs(t - c) <= SPURIOUS_WINDOW_S for c in changes))
    return spurious / hours


def detection_delays(rows: list[dict], system: str) -> dict:
    delays, failed = [], 0
    for c in truth_change_times(rows):
        new_truth = next(r["truth"] for r in rows if r["t"] >= c)
        hit = next((r["t"] - c for r in rows
                    if c <= r["t"] <= c + DETECTION_FAIL_S and r[system] == new_truth), None)
        if hit is None:
            failed += 1
        else:
            delays.append(hit)
    if not delays:
        return {"median_s": None, "p90_s": None, "n": 0, "n_failed": failed}
    ds = sorted(delays)
    p90 = ds[min(len(ds) - 1, max(0, int(0.9 * len(ds) + 0.999999) - 1))]
    return {"median_s": statistics.median(ds), "p90_s": p90, "n": len(ds), "n_failed": failed}


def gaps(rows: list[dict]) -> dict:
    diffs = [b["t"] - a["t"] for a, b in zip(rows, rows[1:])]
    big = [d for d in diffs if d > GAP_S]
    return {"max_gap_s": max(diffs) if diffs else None, "n_gaps_over_5s": len(big),
            "passes": not big}


def summarise(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("empty session log")
    duration_s = rows[-1]["t"] - rows[0]["t"]
    hours = duration_s / 3600.0
    changes = truth_change_times(rows)
    n_labelled = sum(1 for r in rows if r["truth"][0] and r["truth"][1])
    out = {
        "n_hops": len(rows),
        "n_hops_labelled": n_labelled,
        "duration_min": duration_s / 60.0,
        "n_true_changes": len(changes),
        "accuracy": {
            system: {part: _accuracy(rows, system, part) for part in ("joint", "activity", "place")}
            for system in ("s0", "s3")
        },
        "spurious_switches_per_hour": {
            "S0": spurious_per_hour(s0_switch_times(rows), changes, hours),
            "S3_state": spurious_per_hour(s3_gated_switch_times(rows), changes, hours),
            "S3_music": spurious_per_hour([r["t"] for r in rows if r["music_changed"]], changes, hours),
        },
        "detection_delay": {"S0": detection_delays(rows, "s0"), "S3": detection_delays(rows, "s3")},
        "gaps": gaps(rows),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path, nargs="+", help="session CSV(s) exported from the app")
    ap.add_argument("--out", type=Path, help="write the JSON here (default: next to the CSV)")
    args = ap.parse_args(argv)
    for path in args.csv:
        result = summarise(load_rows(path))
        result["source"] = path.name
        out = args.out or path.with_name(path.stem.replace("session_", "walk_") + ".json")
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
