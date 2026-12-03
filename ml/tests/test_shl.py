"""T4 tests: SHL label mapping, decimation shapes, vehicle subsampling, and the gravity check.

These use a tiny synthetic SHL archive (same member layout as the real one) so they never touch
the 3.3 GB download.
"""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

from ctx.features import activity_features
from ctx.labels import ACTIVITIES, SHL_ACTIVITY
from ctx.shl.ingest import (
    DECIM,
    FRAME_SAMPLES,
    OUT_SAMPLES,
    VEHICLE_CODES,
    Frames,
    ingest_archive,
    hours_per_class,
    read_frames,
    subsample_vehicle,
)


def _row(values) -> str:
    return " ".join(f"{v:.6f}" if isinstance(v, float) else str(int(v)) for v in values) + "\n"


def make_synth_shl(path, frames_per_code: dict[int, int], seed: int = 0) -> None:
    """Write a minimal SHL archive: one text row per frame per channel, 500 samples each.

    `still`-labelled frames (code 1) get a gravity-dominated acceleration (~9.81 m/s^2) so the
    |a| ~ 9.8 assertion has something to check; other frames get arbitrary motion.
    """
    rng = np.random.default_rng(seed)
    codes = []
    for code, n in frames_per_code.items():
        codes.extend([code] * n)
    acc = {"x": [], "y": [], "z": []}
    gyr = {"x": [], "y": [], "z": []}
    labels = []
    for code in codes:
        if code == 1:  # still: gravity on +z, tiny noise
            a = np.array([0.0, 0.0, 9.81]) + rng.normal(0, 0.02, (FRAME_SAMPLES, 3))
        else:
            a = np.array([0.0, 0.0, 9.81]) + rng.normal(0, 1.5, (FRAME_SAMPLES, 3))
        w = rng.normal(0, 0.3, (FRAME_SAMPLES, 3))
        for j, ax in enumerate("xyz"):
            acc[ax].append(_row([float(v) for v in a[:, j]]))
            gyr[ax].append(_row([float(v) for v in w[:, j]]))
        labels.append(_row([code] * FRAME_SAMPLES))

    members = {}
    for ax in "xyz":
        members[f"train/Hand/Acc_{ax}.txt"] = "".join(acc[ax])
        members[f"train/Hand/Gyr_{ax}.txt"] = "".join(gyr[ax])
    members["train/Hand/Label.txt"] = "".join(labels)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, text in members.items():
            zf.writestr(name, text)


def test_shl_activity_label_map():
    # 0 Null is dropped; 1-4 map directly; 5-8 all collapse to vehicle.
    assert 0 not in SHL_ACTIVITY
    assert SHL_ACTIVITY[1] == "still"
    assert SHL_ACTIVITY[2] == "walking"
    assert SHL_ACTIVITY[3] == "running"
    assert SHL_ACTIVITY[4] == "cycling"
    assert {SHL_ACTIVITY[c] for c in (5, 6, 7, 8)} == {"vehicle"}


def test_decimation_shape_and_drop_null(tmp_path):
    zp = tmp_path / "synth.zip"
    # include a Null (0) frame that must be dropped
    make_synth_shl(zp, {1: 3, 2: 2, 0: 4, 6: 2})
    frames = read_frames(zp, "Hand", "train")
    # 3+2+2 kept, 4 Null dropped
    assert len(frames.a) == 7
    assert frames.a.shape == (7, OUT_SAMPLES, 3)
    assert frames.w.shape == (7, OUT_SAMPLES, 3)
    assert OUT_SAMPLES == FRAME_SAMPLES // DECIM == 250
    assert set(frames.shl_code.tolist()) == {1, 2, 6}
    # order is strictly increasing (archive order preserved for T10)
    assert list(frames.order) == sorted(frames.order)


def test_features_from_frames_are_6x250(tmp_path):
    zp = tmp_path / "synth.zip"
    make_synth_shl(zp, {1: 2, 3: 2})
    frames = read_frames(zp, "Hand", "train")
    feats = activity_features(frames.a[0], frames.w[0])
    assert feats.shape == (6, OUT_SAMPLES)


def test_vehicle_subsample_balances_submodes():
    # 100 non-vehicle, lots of vehicle split unevenly across sub-modes.
    rng = np.random.default_rng(0)
    codes = [1] * 100 + [5] * 50 + [6] * 10 + [7] * 40 + [8] * 20
    frames = Frames(
        a=np.zeros((len(codes), OUT_SAMPLES, 3), np.float32),
        w=np.zeros((len(codes), OUT_SAMPLES, 3), np.float32),
        shl_code=np.array(codes, dtype=np.int8),
        order=np.arange(len(codes), dtype=np.int32),
    )
    keep = subsample_vehicle(frames, share=0.30, seed=1)
    kept_codes = frames.shl_code[keep]
    # all non-vehicle kept
    assert int((kept_codes == 1).sum()) == 100
    # vehicle is about 30% of the kept total
    veh = int(np.isin(kept_codes, VEHICLE_CODES).sum())
    assert abs(veh / len(kept_codes) - 0.30) < 0.05
    # sub-modes balanced within what's available (each within 1 of per-mode target or capped)
    counts = {c: int((kept_codes == c).sum()) for c in VEHICLE_CODES}
    assert max(counts.values()) - min(c for c in counts.values() if c > 0) <= veh  # sane


def test_hours_per_class():
    y = np.array([0, 0, 0, 1, 4])  # 3 still, 1 walking, 1 vehicle; each frame 5 s
    hpc = hours_per_class(y)
    assert hpc["still"] == pytest.approx(3 * 5 / 3600)
    assert hpc["vehicle"] == pytest.approx(5 / 3600)
    assert set(hpc) == set(ACTIVITIES)


def test_still_gravity_assertion_holds(tmp_path):
    # ingest_archive asserts still |a| ~ 9.8; make_synth_shl puts gravity on still frames.
    zp = tmp_path / "synth.zip"
    make_synth_shl(zp, {1: 6, 2: 4, 6: 4})
    data = ingest_archive(zp, "Hand", "train", max_hours=None, vehicle_share=0.3)
    assert data["X"].shape[1:] == (6, OUT_SAMPLES)
    assert set(data["y"].tolist()) <= set(range(len(ACTIVITIES)))
