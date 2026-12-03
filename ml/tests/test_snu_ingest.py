import numpy as np
import pytest

from ctx.dsp.resample import resample_grid, sliding_windows, window_indices
from ctx.labels import joint_index, place_from_room
from ctx.snu.ingest import GRID_HZ, build_place_windows, ingest_one, load_sessions, Session


def test_resample_to_fixed_grid():
    t = np.array([0.0, 0.1, 0.35, 0.4])
    v = np.array([0.0, 1.0, 3.5, 4.0])
    grid, out = resample_grid(t, v, hz=10.0)
    assert grid[0] == pytest.approx(0.0)
    assert np.allclose(np.diff(grid), 0.1)
    np.testing.assert_allclose(out[:, 0], grid * 10.0, atol=1e-9)  # linear interpolation of y=10t


def test_window_indices_and_shapes():
    assert window_indices(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert window_indices(3, 4, 2) == []
    x = np.arange(20).reshape(10, 2)
    assert sliding_windows(x, 4, 2).shape == (4, 4, 2)


def test_label_maps():
    assert place_from_room("SNUcommons") == "lecture"
    assert place_from_room("biblioteca 7a planta") == "library"
    assert place_from_room("pasillo raro") == "other"
    assert joint_index("still", "library") == 0          # 0*5 + 0
    assert joint_index("vehicle", "other") == 24          # 4*5 + 4


def _fake_session(place="library"):
    return Session("rec", "A", "Cristina", place, "still", "hand", "biblioteca 7a planta", "notes")


def test_ingest_real_recording_if_present():
    from ctx.paths import data_dir

    zp = next(iter(data_dir().glob("library_7th_floor_A-*.zip")), None)
    if zp is None:
        pytest.skip("the real recordings are not in data/")
    ing = ingest_one(zp, _fake_session())
    # common convention: with the phone ~still, |a_total| ~ g
    assert 9.0 < np.median(np.linalg.norm(ing.a, axis=1)) < 10.6
    # down is a unit vector
    np.testing.assert_allclose(np.linalg.norm(ing.down, axis=1), 1.0, atol=1e-6)
    # place-grid rate and positive features
    assert ing.place_feats.shape[1] == 3
    assert np.median(ing.place_feats[:, 0]) > 0  # B_v positive (northern hemisphere)
    wins = build_place_windows([ing])
    assert wins["X"].shape[1:] == (3, 100)
    assert set(wins["place"].tolist()) == {"library"}
    # group and visit_id are present so T9 can do leave-one-recording-out
    assert "visit_id" in wins and "group" in wins
    assert len(wins["group"]) == len(wins["X"]) == len(wins["visit_id"])


def test_sessions_csv_loads():
    from ctx.paths import data_dir

    sessions = load_sessions(data_dir())
    if not sessions:
        pytest.skip("sessions.csv empty")
    assert all(s.phone in ("A", "B") for s in sessions)
    assert {s.place for s in sessions} <= {"library", "lecture", "cafeteria", "parking", "other"}
