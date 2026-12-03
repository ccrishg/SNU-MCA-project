"""LinUCB contextual bandit, the Python twin of ContextCore/Bandit/LinUCB.swift.

Context (36 dims, fixed order): x = [1, activity marginals (5), place marginals (5), joint (25)].
Per arm m: A_m = lambda*I + sum x x^T, b_m = sum r x, theta_m = A_m^-1 b_m.
Score(m) = theta_m . x + alpha * sqrt(x^T A_m^-1 x). Choose argmax.
Cold start: n0 pseudo-observations per joint state with reward 1 for the onboarding LUT mood.
Same math and update order as the Swift version so both reproduce the golden fixtures.
"""

from __future__ import annotations

import numpy as np

from ctx.labels import ACTIVITIES, MOODS, PLACES

DIM = 1 + len(ACTIVITIES) + len(PLACES) + len(ACTIVITIES) * len(PLACES)  # 36
N_STATES = len(ACTIVITIES) * len(PLACES)  # 25


def context_vector(belief: np.ndarray) -> np.ndarray:
    """belief: [25] joint probs -> x [36] = [1, act marginals, place marginals, joint]."""
    belief = np.asarray(belief, dtype=np.float64)
    assert belief.shape == (N_STATES,)
    act = belief.reshape(len(ACTIVITIES), len(PLACES)).sum(axis=1)
    place = belief.reshape(len(ACTIVITIES), len(PLACES)).sum(axis=0)
    return np.concatenate([[1.0], act, place, belief])


def one_hot_context(state_index: int) -> np.ndarray:
    b = np.zeros(N_STATES)
    b[state_index] = 1.0
    return context_vector(b)


class LinUCB:
    def __init__(self, alpha: float = 0.3, lam: float = 1.0, n0: float = 2.0,
                 n_arms: int = len(MOODS), prior_lut: list[int] | None = None):
        self.alpha = alpha
        self.lam = lam
        self.n0 = n0
        self.d = DIM
        self.A = np.stack([np.eye(self.d) * lam for _ in range(n_arms)])
        self.b = np.zeros((n_arms, self.d))
        if prior_lut is not None:
            self._inject_prior(prior_lut)

    @property
    def n_arms(self) -> int:
        return self.A.shape[0]

    def _inject_prior(self, lut: list[int]) -> None:
        reps = int(round(self.n0))
        for state in range(N_STATES):
            x = one_hot_context(state)
            arm = lut[state]
            for _ in range(reps):
                self.update(arm, x, 1.0)

    def scores(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(self.n_arms)
        for m in range(self.n_arms):
            ainv = np.linalg.inv(self.A[m])
            theta = ainv @ self.b[m]
            mean = theta @ x
            var = x @ ainv @ x
            out[m] = mean + self.alpha * np.sqrt(max(var, 0.0))
        return out

    def select(self, belief: np.ndarray) -> int:
        return int(np.argmax(self.scores(context_vector(belief))))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x

    def snapshot(self) -> dict:
        return {"dimension": self.d, "A": self.A.reshape(self.n_arms, -1).tolist(),
                "b": self.b.tolist()}
