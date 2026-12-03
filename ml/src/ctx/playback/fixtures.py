"""Golden bandit fixtures so the Swift LinUCB matches this Python reference (tolerance 1e-9).

Writes bandit_cold_start.json into the Swift test bundle: the onboarding LUT, and for a set of pure
joint-state beliefs the expected selected arm and the per-arm scores after the cold-start prior.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ctx.labels import MOODS
from ctx.playback.linucb import LinUCB, context_vector, one_hot_context
from ctx.playback.onboarding import default_lut
from ctx.paths import repo_root

FIXTURES = repo_root() / "ios" / "ContextCore" / "Tests" / "ContextCoreTests" / "Fixtures"


def run() -> str:
    lut = default_lut()
    # alpha=0 so scores are deterministic means, easy to compare exactly across languages.
    bandit = LinUCB(alpha=0.0, lam=1.0, n0=2.0, prior_lut=lut)
    cases = []
    for state in [0, 7, 12, 18, 24]:  # a spread of joint states
        x = one_hot_context(state)
        scores = bandit.scores(x)
        cases.append({
            "state_index": state,
            "selected_arm": int(np.argmax(scores)),
            "scores": [round(float(s), 9) for s in scores],
        })
    fixture = {
        "config": {"alpha_ucb": 0.0, "lambda": 1.0, "n0": 2.0},
        "lut": lut,
        "moods": MOODS,
        "cases": cases,
    }
    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / "bandit_cold_start.json"
    path.write_text(json.dumps(fixture, indent=0))
    return path.name


def main() -> int:
    name = run()
    print(f"Wrote {name} to {FIXTURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
