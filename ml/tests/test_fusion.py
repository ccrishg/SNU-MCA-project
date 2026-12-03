"""T10 tests: HMM forward correctness, S0-reduction, fusion_params schema, and golden parity.

- the forward belief sums to 1;
- S3 reduces to S0 (per-window argmax) when T = identity, kappa = 1, flat priors and theta = 0;
- ml/artifacts/fusion_params.json matches the section-8 contract (25 states, 25x25 log transition,
  5/5 priors, scalar kappa/theta/k/hop_s) when present;
- the Python HMM reproduces the exported hmm_*.json golden fixtures exactly (so the Swift port can
  be checked against the same vectors within 1e-6).

These do not need the trained models; they build small params in-memory, except the schema and the
fixture checks which read the artifacts written by `make fusion` (skipped if absent).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ctx.fusion.hmm import (
    N_ACT,
    N_PLACE,
    N_STATES,
    ContextHMM,
    HMMParams,
    argmax_first,
    run_s0,
    run_s3,
)
from ctx.paths import artifacts_dir, repo_root

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"


def _identity_log_transition() -> np.ndarray:
    log_T = np.full((N_STATES, N_STATES), -np.inf)
    np.fill_diagonal(log_T, 0.0)
    return log_T


def _flat_transition() -> np.ndarray:
    return np.full((N_STATES, N_STATES), np.log(1.0 / N_STATES))


def _rng_logits(rng, n):
    return rng.normal(0, 2.0, n)


def test_belief_sums_to_one():
    rng = np.random.default_rng(0)
    params = HMMParams(states=[str(i) for i in range(N_STATES)],
                       log_transition=_flat_transition(),
                       prior_activity=np.ones(N_ACT), prior_place=np.ones(N_PLACE),
                       kappa=1.3, theta=0.6, k=3, hop_s=2.5)
    hmm = ContextHMM(params, temp_activity=1.1, temp_place=0.9)
    hmm.reset()
    for _ in range(20):
        belief, _ = hmm.step(_rng_logits(rng, N_ACT), _rng_logits(rng, N_PLACE))
        assert belief.shape == (N_STATES,)
        assert np.isclose(belief.sum(), 1.0, atol=1e-12)
        assert np.all(belief >= 0)


def test_s3_reduces_to_s0_with_flat_transition():
    """The HMM reduces to the per-window LUT (S0) under the no-information transition.

    Note on the plan wording ("T = identity"): with the fixed Swift forward alpha_t ~ e_t (T^T
    alpha_{t-1}), a *diagonal* identity T makes T^T alpha_{t-1} = alpha_{t-1}, i.e. a running product
    of emissions (an evidence accumulator), which is NOT the per-window argmax. The transition that
    actually erases the temporal prior is the UNIFORM/flat one (every row = 1/25): then
    T^T alpha_{t-1} is constant, so alpha_t ~ e_t and the belief argmax equals the per-window argmax.
    So the correct "S3 == S0" condition is a flat transition with kappa=1, flat priors, temp=1,
    theta=0. This is the faithful reduction; the plan's "identity" is read as "no-information".
    """
    rng = np.random.default_rng(1)
    params = HMMParams(states=[str(i) for i in range(N_STATES)],
                       log_transition=_flat_transition(),
                       prior_activity=np.ones(N_ACT), prior_place=np.ones(N_PLACE),
                       kappa=1.0, theta=0.0, k=1, hop_s=2.5)
    routine = [(_rng_logits(rng, N_ACT), _rng_logits(rng, N_PLACE)) for _ in range(30)]
    s0 = run_s0(routine, temp_activity=1.0, temp_place=1.0)
    s3 = run_s3(routine, params, temp_activity=1.0, temp_place=1.0)
    assert s3["states"] == s0["states"]


def test_s3_belief_argmax_tracks_emission_under_flat_transition():
    """Under the flat transition + kappa=1 + flat priors, the per-hop belief argmax equals the joint
    argmax of the calibrated per-window posteriors."""
    rng = np.random.default_rng(2)
    params = HMMParams(states=[str(i) for i in range(N_STATES)],
                       log_transition=_flat_transition(),
                       prior_activity=np.ones(N_ACT), prior_place=np.ones(N_PLACE),
                       kappa=1.0, theta=0.0, k=1, hop_s=2.5)
    hmm = ContextHMM(params, 1.0, 1.0)
    hmm.reset()
    for _ in range(15):
        a = _rng_logits(rng, N_ACT)
        l = _rng_logits(rng, N_PLACE)
        belief, _ = hmm.step(a, l)
        expected = argmax_first(a) * N_PLACE + argmax_first(l)
        assert argmax_first(belief) == expected


def test_identity_transition_is_evidence_accumulator_not_s0():
    """Documents the opposite: a literal diagonal identity accumulates evidence across hops, so its
    belief argmax is NOT in general the per-window argmax (hence the flat-transition reduction)."""
    rng = np.random.default_rng(7)
    params = HMMParams(states=[str(i) for i in range(N_STATES)],
                       log_transition=_identity_log_transition(),
                       prior_activity=np.ones(N_ACT), prior_place=np.ones(N_PLACE),
                       kappa=1.0, theta=0.0, k=1, hop_s=2.5)
    hmm = ContextHMM(params, 1.0, 1.0)
    hmm.reset()
    mismatches = 0
    for _ in range(20):
        a = _rng_logits(rng, N_ACT)
        l = _rng_logits(rng, N_PLACE)
        belief, _ = hmm.step(a, l)
        if argmax_first(belief) != argmax_first(a) * N_PLACE + argmax_first(l):
            mismatches += 1
    assert mismatches > 0


def test_gate_fires_after_k_consecutive_hops():
    params = HMMParams(states=[str(i) for i in range(N_STATES)],
                       log_transition=_flat_transition(),
                       prior_activity=np.ones(N_ACT), prior_place=np.ones(N_PLACE),
                       kappa=2.0, theta=0.5, k=3, hop_s=2.5)
    hmm = ContextHMM(params, 1.0, 1.0)
    hmm.reset()
    a = np.array([6.0, 0, 0, 0, 0])
    l = np.array([6.0, 0, 0, 0, 0])
    fires = [hmm.step(a, l)[1] for _ in range(6)]
    # first fire on the 3rd hop (reaches k), then again on the 6th (counter reset after fire)
    assert fires == [False, False, True, False, False, True]


# --- schema and golden parity (read artifacts; skip if `make fusion` has not run) ---

def test_fusion_params_schema():
    path = artifacts_dir() / "fusion_params.json"
    if not path.exists():
        pytest.skip("fusion_params.json not built yet (run `make fusion`)")
    d = json.loads(path.read_text())
    assert set(d) == {"states", "log_transition", "prior_activity", "prior_place",
                      "kappa", "theta", "k", "hop_s"}
    assert len(d["states"]) == N_STATES
    assert len(d["log_transition"]) == N_STATES
    for row in d["log_transition"]:
        assert len(row) == N_STATES
    assert len(d["prior_activity"]) == N_ACT
    assert len(d["prior_place"]) == N_PLACE
    assert isinstance(d["k"], int)
    for key in ("kappa", "theta", "hop_s"):
        assert isinstance(d[key], (int, float))
    # rows normalise to 1 in natural space (ignoring -inf entries).
    lt = np.asarray(d["log_transition"])
    row_sums = np.exp(lt).sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-9)
    # priors are positive.
    assert np.all(np.asarray(d["prior_activity"]) > 0)
    assert np.all(np.asarray(d["prior_place"]) > 0)


@pytest.mark.parametrize("fixture_name", ["hmm_sequence.json", "hmm_reduction.json"])
def test_python_hmm_reproduces_golden_fixture(fixture_name):
    path = FIXTURES / fixture_name
    if not path.exists():
        pytest.skip(f"{fixture_name} not built yet (run `make fusion`)")
    data = json.loads(path.read_text())
    params = HMMParams.from_json(data["params"])
    hmm = ContextHMM(params,
                     temp_activity=data["temperature_activity"],
                     temp_place=data["temperature_place"])
    hmm.reset()
    for step in data["steps"]:
        belief, sw = hmm.step(np.asarray(step["activity_logits"]),
                              np.asarray(step["place_logits"]))
        assert np.allclose(belief, np.asarray(step["expected_joint"]), atol=1e-6)
        assert bool(sw) == bool(step["expected_should_switch"])
