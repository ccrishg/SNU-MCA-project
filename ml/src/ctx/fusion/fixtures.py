"""Golden fixtures for the Swift ContextHMM (docs/PLAN.md section 8, tolerance 1e-6).

Each `hmm_*.json` fixture carries:
  - the full FusionParams JSON (so the Swift test builds the exact same HMM),
  - the temperatures (activity, place),
  - a short sequence of per-hop inputs (activity_logits[5], place_logits[5]),
  - the expected per-hop output computed by THIS Python HMM: the ContextBelief joint vector [25]
    and the shouldSwitch flag.

The Swift ContextHMM must reproduce `expected[t].joint` within 1e-6 and `expected[t].should_switch`
exactly. Because the Python forward step mirrors the Swift one (log-space, same normalisation, same
gate), this is a true cross-language check. No existing fixture is overwritten (new `hmm_*` names).
"""

from __future__ import annotations

import json

import numpy as np

from ctx.fusion.hmm import ContextHMM, HMMParams
from ctx.paths import repo_root

FIXTURES = (repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures")


def _round(x) -> list:
    return np.asarray(x, dtype=np.float64).round(12).tolist()


def _sequence_fixture(params: HMMParams, temp_a: float, temp_l: float,
                      inputs: list[tuple[list[float], list[float]]]) -> dict:
    hmm = ContextHMM(params, temp_activity=temp_a, temp_place=temp_l)
    hmm.reset()
    steps = []
    for a_logits, l_logits in inputs:
        belief, sw = hmm.step(np.asarray(a_logits), np.asarray(l_logits))
        steps.append({
            "activity_logits": _round(a_logits),
            "place_logits": _round(l_logits),
            "expected_joint": _round(belief),
            "expected_should_switch": bool(sw),
        })
    return {
        "params": params.to_json(),
        "temperature_activity": float(temp_a),
        "temperature_place": float(temp_l),
        "steps": steps,
    }


def _calibrated_inputs() -> list[tuple[list[float], list[float]]]:
    """A deterministic, varied input sequence that exercises a change gate.

    Starts confident in (still, library), then switches to (walking, cafeteria) and holds it long
    enough for the gate to fire, then a noisy hop, then confident (still, parking).
    """
    rng = np.random.default_rng(42)
    seq: list[tuple[list[float], list[float]]] = []

    def peak(idx_a, idx_l, sharp=5.0, noise=0.4):
        a = rng.normal(0, noise, 5)
        a[idx_a] += sharp
        l = rng.normal(0, noise, 5)
        l[idx_l] += sharp
        return a.tolist(), l.tolist()

    # 3 hops: still(0), library(0)
    for _ in range(3):
        seq.append(peak(0, 0))
    # 5 hops: walking(1), cafeteria(2)  -> gate should fire mid-run
    for _ in range(5):
        seq.append(peak(1, 2))
    # 1 noisy/ambiguous hop
    amb_a = rng.normal(0, 0.5, 5).tolist()
    amb_l = rng.normal(0, 0.5, 5).tolist()
    seq.append((amb_a, amb_l))
    # 4 hops: still(0), parking(3)
    for _ in range(4):
        seq.append(peak(0, 3))
    return seq


def _reduction_params(base: HMMParams) -> HMMParams:
    """Params where S3 reduces to S0: the no-information (uniform/flat) transition, kappa=1, flat
    priors, theta=0. Then alpha_t ~ e_t so the belief argmax equals the per-window argmax joint.

    (A literal diagonal identity would instead accumulate evidence; see test_fusion.py. The flat
    transition is the faithful reduction and is also the clean log-space case for the Swift port:
    every log-transition entry is a finite log(1/25).)
    """
    n = base.log_transition.shape[0]
    log_T = np.full((n, n), np.log(1.0 / n))
    return HMMParams(states=base.states, log_transition=log_T,
                     prior_activity=np.ones(5), prior_place=np.ones(5),
                     kappa=1.0, theta=0.0, k=1, hop_s=base.hop_s)


def write_fixtures(params: HMMParams, temp_a: float, temp_l: float) -> list[str]:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Calibrated HMM on a varied sequence (the real deployed params).
    seq = _calibrated_inputs()
    data = _sequence_fixture(params, temp_a, temp_l, seq)
    data["description"] = ("Calibrated HMM (deployed fusion_params.json) over a 13-hop sequence; "
                           "verifies the Swift forward belief (1e-6) and the change gate.")
    (FIXTURES / "hmm_sequence.json").write_text(json.dumps(data, indent=0))
    written.append("hmm_sequence.json")

    # 2. Flat-transition reduction (S3 == S0 per-window; kappa=1, flat priors, theta=0).
    redp = _reduction_params(params)
    data2 = _sequence_fixture(redp, 1.0, 1.0, seq)
    data2["description"] = ("Flat (uniform) transition, kappa=1, flat priors, temperature 1, "
                            "theta=0: the HMM belief argmax must equal the per-window argmax joint "
                            "(S3 reduces to S0). Also exercises the gate firing every hop (k=1).")
    (FIXTURES / "hmm_reduction.json").write_text(json.dumps(data2, indent=0))
    written.append("hmm_reduction.json")

    return written
