"""The 25-state joint HMM forward recursion and the S0..S3 fusion systems.

The math MUST match `ios/ContextCore/Sources/ContextCore/Fusion/ContextHMM.swift` bit-for-bit (the
Swift golden tests assert parity within 1e-6). The invariants replicated here:

- Joint index `s = activity * 5 + place` (Types.swift / labels.joint_index).
- Calibrated posteriors `q = softmax(logits / temperature)`, computed stably (subtract the max).
- Log emission `log e(a,l) = kappa * ( log qA(a) - log piA(a) + log qL(l) - log piL(l) )`,
  built in log space so raising to kappa never underflows.
- Forward hop in log space:
    first hop   log alpha_0 = log e_0                     (flat state prior times the emission)
    otherwise   log pred(j) = logsumexp_i( logAlpha[i] + logTransition[i][j] )   ( = log (T^T alpha)_j )
                log alpha_t(j) = log pred(j) + log e_t(j)
  then subtract logsumexp over j (normalise), exponentiate, renormalise to sum to 1.
- Change gate: count consecutive hops where the belief argmax probability exceeds theta AND stays on
  the same joint state; fire `should_switch` on the hop that reaches k, then reset the counter and
  the run state. If the argmax <= theta or jumps to another state, the counter resets.

`zero -> -inf` logs (safe_log) and the all `-inf` -> uniform fallback mirror the Swift code too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ctx.labels import ACTIVITIES, PLACES

N_ACT = len(ACTIVITIES)   # 5
N_PLACE = len(PLACES)     # 5
N_STATES = N_ACT * N_PLACE  # 25


def safe_log(x: np.ndarray | float) -> np.ndarray:
    """log mapping 0 (and negatives) to -inf instead of raising, like Swift `safeLog`."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(x.shape, -np.inf, dtype=np.float64)
    pos = x > 0
    out[pos] = np.log(x[pos])
    return out


def log_sum_exp(xs: np.ndarray) -> float:
    """Stable log-sum-exp over a 1-D vector; returns -inf for an all -inf input (like Swift)."""
    xs = np.asarray(xs, dtype=np.float64)
    m = xs.max()
    if m == -np.inf:
        return -np.inf
    return float(m + np.log(np.exp(xs - m).sum()))


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature-scaled softmax, stabilised by subtracting the max (matches Swift `softmax`)."""
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.size > 0, "softmax of empty array"
    assert temperature > 0, "temperature must be positive"
    scaled = logits / temperature
    m = scaled.max()
    exps = np.exp(scaled - m)
    return exps / exps.sum()


@dataclass
class HMMParams:
    """In-memory mirror of ml/artifacts/fusion_params.json (section 8 contract)."""

    states: list[str]
    log_transition: np.ndarray  # [25, 25] natural log, row-major: element [i][j] = log P(j|i)
    prior_activity: np.ndarray  # [5]
    prior_place: np.ndarray     # [5]
    kappa: float
    theta: float
    k: int
    hop_s: float

    def __post_init__(self) -> None:
        self.log_transition = np.asarray(self.log_transition, dtype=np.float64)
        self.prior_activity = np.asarray(self.prior_activity, dtype=np.float64)
        self.prior_place = np.asarray(self.prior_place, dtype=np.float64)
        assert self.log_transition.shape == (N_STATES, N_STATES)
        assert self.prior_activity.shape == (N_ACT,)
        assert self.prior_place.shape == (N_PLACE,)

    def to_json(self) -> dict:
        # Clamp -inf (log of a zero transition) to a large finite negative so the output is STANDARD
        # JSON: Python's json writes -inf as "-Infinity", which Swift's JSONSerialization rejects.
        # exp(-1e30) == 0, so the HMM math is unchanged on both sides.
        log_T = np.where(np.isneginf(self.log_transition), -1e30, self.log_transition)
        return {
            "states": list(self.states),
            "log_transition": log_T.tolist(),
            "prior_activity": self.prior_activity.tolist(),
            "prior_place": self.prior_place.tolist(),
            "kappa": float(self.kappa),
            "theta": float(self.theta),
            "k": int(self.k),
            "hop_s": float(self.hop_s),
        }

    @classmethod
    def from_json(cls, d: dict) -> "HMMParams":
        return cls(
            states=list(d["states"]),
            log_transition=np.asarray(d["log_transition"], dtype=np.float64),
            prior_activity=np.asarray(d["prior_activity"], dtype=np.float64),
            prior_place=np.asarray(d["prior_place"], dtype=np.float64),
            kappa=float(d["kappa"]),
            theta=float(d["theta"]),
            k=int(d["k"]),
            hop_s=float(d["hop_s"]),
        )


def log_emission(activity_logits: np.ndarray, place_logits: np.ndarray, params: HMMParams,
                 temp_activity: float, temp_place: float) -> np.ndarray:
    """log e(s) over the 25 joint states, matching the Swift step()."""
    q_a = softmax(activity_logits, temperature=temp_activity)
    q_l = softmax(place_logits, temperature=temp_place)
    log_qa = safe_log(q_a)
    log_ql = safe_log(q_l)
    log_pia = safe_log(params.prior_activity)
    log_pil = safe_log(params.prior_place)
    act_term = log_qa - log_pia                 # [5]
    place_term = log_ql - log_pil               # [5]
    # s = a*5 + l  ->  outer sum, flattened row-major
    e = params.kappa * (act_term[:, None] + place_term[None, :])  # [5,5]
    return e.reshape(N_STATES)


@dataclass
class ContextHMM:
    """Forward-recursion HMM with the consecutive-hop change gate. Reference-type semantics:

    one instance owns the mutable recursion state (`log_alpha`, gate counters). Call `reset()` to
    start a new sequence. Mirrors the Swift `ContextHMM` class.
    """

    params: HMMParams
    temp_activity: float = 1.0
    temp_place: float = 1.0
    log_alpha: np.ndarray | None = field(default=None, init=False)
    _hops_above_theta: int = field(default=0, init=False)
    _run_state: int = field(default=-1, init=False)

    def reset(self) -> None:
        self.log_alpha = None
        self._hops_above_theta = 0
        self._run_state = -1

    def step(self, activity_logits: np.ndarray, place_logits: np.ndarray) -> tuple[np.ndarray, bool]:
        """One forward hop. Returns (belief[25] summing to ~1, should_switch)."""
        log_e = log_emission(activity_logits, place_logits, self.params,
                             self.temp_activity, self.temp_place)

        if self.log_alpha is None:
            log_next = log_e.copy()
        else:
            prev = self.log_alpha
            lt = self.params.log_transition  # [i,j] = log P(j|i)
            log_next = np.empty(N_STATES, dtype=np.float64)
            for j in range(N_STATES):
                terms = prev + lt[:, j]        # logAlpha[i] + logTransition[i][j]
                log_next[j] = log_sum_exp(terms) + log_e[j]

        norm = log_sum_exp(log_next)
        if norm == -np.inf:
            uniform = np.full(N_STATES, 1.0 / N_STATES, dtype=np.float64)
            self.log_alpha = np.log(uniform)
        else:
            self.log_alpha = log_next - norm

        joint = np.exp(self.log_alpha)
        s = joint.sum()
        if s > 0:
            joint = joint / s

        top = int(np.argmax(joint))
        should_switch = False
        if joint[top] > self.params.theta:
            if top == self._run_state:
                self._hops_above_theta += 1
            else:
                self._run_state = top
                self._hops_above_theta = 1
            if self._hops_above_theta >= self.params.k:
                should_switch = True
                self._hops_above_theta = 0
                self._run_state = -1
        else:
            self._hops_above_theta = 0
            self._run_state = -1

        return joint, should_switch


# ---------------------------------------------------------------------------
# argmax matching Swift Types.swift `argmax` (first max wins on ties).
def argmax_first(xs: np.ndarray) -> int:
    xs = np.asarray(xs)
    best = 0
    for i in range(1, xs.size):
        if xs[i] > xs[best]:
            best = i
    return int(best)


# ---------------------------------------------------------------------------
# The four comparison systems (docs/PLAN.md "Sistemas comparados").
#
# Each takes a routine: a list of per-hop (activity_logits[5], place_logits[5]) and returns a
# per-hop predicted joint-state index plus the hops where the *music changes* (a discrete switch).
#
# S0: lookup table over the per-window argmax (the M1 baseline). The "table" here is just the
#     identity joint = argmax(qA)*5 + argmax(qL); the music-change event is any change of that
#     per-window joint state.
# S1: k-window majority vote of the S0 per-window joint state. Music changes when the vote changes.
# S2: uncalibrated HMM (T=1, kappa=1): the forward belief argmax; music changes on the gate.
# S3: calibrated HMM + gate (the deployed system): belief argmax; music changes on the gate.


def _per_window_joint(activity_logits: np.ndarray, place_logits: np.ndarray,
                      temp_activity: float, temp_place: float) -> int:
    q_a = softmax(activity_logits, temperature=temp_activity)
    q_l = softmax(place_logits, temperature=temp_place)
    return argmax_first(q_a) * N_PLACE + argmax_first(q_l)


def run_s0(routine: list[tuple[np.ndarray, np.ndarray]],
           temp_activity: float = 1.0, temp_place: float = 1.0) -> dict:
    """Lookup table over the per-window argmax. Switch = any change of the per-window joint state."""
    states = [_per_window_joint(a, l, temp_activity, temp_place) for a, l in routine]
    switches = [False] + [states[t] != states[t - 1] for t in range(1, len(states))]
    return {"states": states, "switches": switches, "beliefs": None}


def run_s1(routine: list[tuple[np.ndarray, np.ndarray]], k: int,
           temp_activity: float = 1.0, temp_place: float = 1.0) -> dict:
    """k-window majority vote over the S0 per-window joint state (trailing window of length k)."""
    raw = [_per_window_joint(a, l, temp_activity, temp_place) for a, l in routine]
    voted: list[int] = []
    for t in range(len(raw)):
        lo = max(0, t - k + 1)
        window = raw[lo:t + 1]
        # majority vote; ties broken by the smallest state index (deterministic)
        counts = np.bincount(window, minlength=N_STATES)
        voted.append(argmax_first(counts))
    switches = [False] + [voted[t] != voted[t - 1] for t in range(1, len(voted))]
    return {"states": voted, "switches": switches, "beliefs": None}


def _run_hmm(routine: list[tuple[np.ndarray, np.ndarray]], params: HMMParams,
             temp_activity: float, temp_place: float) -> dict:
    hmm = ContextHMM(params, temp_activity=temp_activity, temp_place=temp_place)
    hmm.reset()
    states: list[int] = []
    switches: list[bool] = []
    beliefs: list[np.ndarray] = []
    for a, l in routine:
        belief, sw = hmm.step(a, l)
        states.append(argmax_first(belief))
        switches.append(sw)
        beliefs.append(belief)
    return {"states": states, "switches": switches, "beliefs": np.asarray(beliefs)}


def run_s2(routine: list[tuple[np.ndarray, np.ndarray]], params: HMMParams) -> dict:
    """Uncalibrated HMM: temperature 1 and kappa 1 (identity sharpening)."""
    p2 = HMMParams(states=params.states, log_transition=params.log_transition,
                   prior_activity=params.prior_activity, prior_place=params.prior_place,
                   kappa=1.0, theta=params.theta, k=params.k, hop_s=params.hop_s)
    return _run_hmm(routine, p2, temp_activity=1.0, temp_place=1.0)


def run_s3(routine: list[tuple[np.ndarray, np.ndarray]], params: HMMParams,
           temp_activity: float, temp_place: float) -> dict:
    """Calibrated HMM + gate (the deployed system)."""
    return _run_hmm(routine, params, temp_activity=temp_activity, temp_place=temp_place)
