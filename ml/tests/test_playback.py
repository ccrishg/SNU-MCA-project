import json

import numpy as np
import pytest

from ctx.labels import MOODS
from ctx.playback.linucb import DIM, LinUCB, context_vector, one_hot_context
from ctx.playback.onboarding import default_lut, onboarding_config


def test_context_vector_layout():
    assert DIM == 36
    b = np.zeros(25)
    b[7] = 1.0  # walking(1)*5 + cafeteria(2)
    x = context_vector(b)
    assert x.shape == (36,)
    assert x[0] == 1.0
    assert x[1 + 1] == 1.0        # activity marginal: walking
    assert x[1 + 5 + 2] == 1.0    # place marginal: cafeteria


def test_cold_start_matches_lut():
    lut = default_lut()
    bandit = LinUCB(alpha=0.0, n0=5, prior_lut=lut)
    for state in range(25):
        x = one_hot_context(state)
        assert int(np.argmax(bandit.scores(x))) == lut[state]


def test_update_is_deterministic_and_raises_score():
    x = one_hot_context(12)
    a = LinUCB(alpha=0.0)
    before = a.scores(x)[2]
    a.update(2, x, 1.0)
    after = a.scores(x)[2]
    assert after > before
    b = LinUCB(alpha=0.0)
    b.update(2, x, 1.0)
    assert abs(b.scores(x)[2] - after) < 1e-12


def test_onboarding_default_overrides():
    cfg = onboarding_config()
    lut = cfg["mood_for_state"]
    assert len(lut) == 25
    # still + library -> calm (place override)
    from ctx.labels import joint_index
    assert MOODS[lut[joint_index("still", "library")]] == "calm"
    # running + gym-less -> energetic (activity, no override for running)
    assert MOODS[lut[joint_index("running", "parking")]] == "energetic"
    # vehicle -> commute
    assert MOODS[lut[joint_index("vehicle", "other")]] == "commute"


def test_simulator_linucb_not_worse_than_lut(tmp_path, monkeypatch):
    import ctx.playback.simulate as sim
    # Write the 5-seed summary to tmp, not over results/playback/metrics.json (the 30-seed result the
    # report uses); the S3 beliefs are still read from the real results/ folder.
    real_results = sim.results_dir()
    (tmp_path / "fusion").mkdir()
    beliefs = real_results / "fusion" / "beliefs_S3.parquet"
    if beliefs.exists():
        (tmp_path / "fusion" / "beliefs_S3.parquet").symlink_to(beliefs)
    monkeypatch.setattr(sim, "results_dir", lambda: tmp_path)
    summary = sim.run(seeds=5, plot=False)
    assert (tmp_path / "playback" / "metrics.json").exists()
    # LinUCB should adapt: final regret <= static LUT (allow a small slack for noise)
    assert summary["linucb"]["final_regret_mean"] <= summary["lut"]["final_regret_mean"] + 1e-6


def test_fixture_generation(tmp_path, monkeypatch):
    import ctx.playback.fixtures as fx
    monkeypatch.setattr(fx, "FIXTURES", tmp_path)
    name = fx.run()
    data = json.loads((tmp_path / name).read_text())
    assert len(data["cases"]) == 5
    assert data["lut"] == default_lut()
