"""Learn the HMM parameters (docs/PLAN.md section 5 "HMM (fusión)").

Transition `T((a,l)->(a',l')) \\propto P(a'|a) * P(l'|l) * C(a',l')`, normalised per row, then stored
as a natural-log 25x25 matrix (section 8 contract: element [i][j] = log P(j|i)).

Sources (and what is real vs assumed, documented for the report):
- `P(a'|a)` and mean activity dwell: REAL, from the SHL label sequences cached by T4
  (`data/interim/shl/<split>_Hand.npz`, per-frame `y` activity index + `order` stream position).
  Self-transition `P_aa = exp(-hop / mean_dwell_a)` with the fusion hop (2.5 s). The off-diagonal is
  split by the empirical SHL segment-to-segment transition frequencies.
- `pi_A` (prior_activity): REAL, SHL training class counts.
- `pi_L` (prior_place): REAL, place training-window counts (results/place/metrics.json).
- `P(l'|l)` place stay-probability: there is only one visit per place and no `other` recorded in the
  SNU data, and no aligned activity+place, so a plausible stay-probability is ASSUMED (documented):
  a high self-stay with the only off-diagonal mass going through `other` (section 5: "solo se cambia
  de lugar pasando por other"). When the new activity is `still`, changing place is given a minimal
  epsilon (section 5).
- `C(a',l')` activity-place co-occurrence: there is NO aligned data, so a WEAK/UNIFORM Dirichlet(1)
  prior is used (C == 1 everywhere, i.e. no co-occurrence preference). This is a known limitation
  already noted in the plan; it must be confirmed by the human.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ctx.fusion.hmm import N_ACT, N_PLACE, N_STATES, HMMParams
from ctx.labels import ACTIVITIES, PLACES
from ctx.paths import repo_root

# The fusion runs per hop; the place windows hop at 2.5 s (ctx.snu.ingest PLACE_HOP_S) and the
# activity CNN also runs every 2.5 s (section 5). So the HMM hop is 2.5 s.
HOP_S = 2.5

# Place transition assumptions (documented, not learned - no multi-place routine data).
PLACE_STAY = 0.97          # self-stay probability per hop for a place
STILL_PLACE_EPS = 1e-3     # when the new activity is still, changing place is near-impossible
OTHER_INDEX = PLACES.index("other")


@dataclass
class ActivityStats:
    """Per-hop activity transition and dwell, learned from SHL."""

    transition: np.ndarray  # [5,5] P(a'|a) at the fusion hop
    mean_dwell_s: np.ndarray  # [5] mean dwell seconds per activity
    prior: np.ndarray       # [5] SHL training class frequency (pi_A)
    n_frames: int


def learn_activity_from_shl(npz_path, hop_s: float = HOP_S) -> ActivityStats:
    """Estimate P(a'|a), mean dwell and pi_A from the SHL per-frame label stream.

    The SHL cache stores one activity label `y` (0..4) per 5 s frame and `order`, the frame's
    position in the original decimated stream. Frames with consecutive `order` are temporally
    adjacent; a jump in `order` is a cut (subsampling boundary) and is not counted as a transition.
    Self-transition at the fusion hop is `exp(-hop / mean_dwell)`; the off-diagonal mass is split by
    the empirical segment-to-segment transition frequencies.
    """
    z = np.load(npz_path, allow_pickle=True)
    y = np.asarray(z["y"], dtype=int)
    order = np.asarray(z["order"], dtype=int)

    idx = np.argsort(order, kind="stable")
    y = y[idx]
    order = order[idx]

    # Dwell: run lengths of a constant activity over contiguous `order`.
    dwell_frames: dict[int, list[int]] = {a: [] for a in range(N_ACT)}
    # Segment-to-segment transitions: when activity changes across a contiguous order step.
    seg_trans = np.zeros((N_ACT, N_ACT), dtype=float)

    run_act = int(y[0])
    run_len = 1
    for i in range(1, len(order)):
        contiguous = (order[i] - order[i - 1] == 1)
        if contiguous and y[i] == run_act:
            run_len += 1
            continue
        # a run ends (either a cut, or the activity changed)
        dwell_frames[run_act].append(run_len)
        if contiguous and y[i] != run_act:
            seg_trans[run_act, int(y[i])] += 1
        run_act = int(y[i])
        run_len = 1
    dwell_frames[run_act].append(run_len)

    frame_s = 5.0  # SHL frames are 5 s windows
    mean_dwell_s = np.empty(N_ACT, dtype=np.float64)
    for a in range(N_ACT):
        runs = np.asarray(dwell_frames[a], dtype=float)
        # mean dwell in seconds; guard an unseen activity with a long default (stays put).
        mean_dwell_s[a] = runs.mean() * frame_s if runs.size else 600.0

    # Per-hop transition: self-stay from dwell, off-diagonal shaped by SHL segment transitions.
    transition = np.zeros((N_ACT, N_ACT), dtype=np.float64)
    for a in range(N_ACT):
        p_stay = float(np.exp(-hop_s / mean_dwell_s[a]))
        transition[a, a] = p_stay
        off = seg_trans[a].copy()
        off[a] = 0.0
        if off.sum() > 0:
            off = off / off.sum()
        else:
            # never observed leaving this activity: spread the leaving mass uniformly
            off = np.ones(N_ACT) / (N_ACT - 1)
            off[a] = 0.0
        transition[a] += (1.0 - p_stay) * off

    # pi_A: SHL training class frequency. NOTE: the T4 cache is deliberately class-balanced
    # (6 h/class), so this comes out ~uniform [0.2]*5 and the emission's `q_A/pi_A` ratio is
    # effectively un-reweighted for activity. That is faithful to the training set actually used
    # (balanced), not a bug; a full, unbalanced SHL ingest would give an informative pi_A here.
    counts = np.bincount(y, minlength=N_ACT).astype(np.float64)
    prior = counts / counts.sum()

    return ActivityStats(transition=transition, mean_dwell_s=mean_dwell_s,
                         prior=prior, n_frames=int(len(y)))


def place_transition(stay: float = PLACE_STAY) -> np.ndarray:
    """P(l'|l) at the fusion hop. High self-stay; the only cross-place mass goes through `other`.

    Assumed, not learned (single-visit data, no `other` recorded). Documented in the module header.
    """
    T = np.zeros((N_PLACE, N_PLACE), dtype=np.float64)
    for l in range(N_PLACE):
        T[l, l] = stay
        leave = 1.0 - stay
        if l == OTHER_INDEX:
            # from `other` you can enter any real place uniformly
            others = [p for p in range(N_PLACE) if p != OTHER_INDEX]
            for p in others:
                T[l, p] += leave / len(others)
        else:
            # from a real place you only leave via `other`
            T[l, OTHER_INDEX] += leave
    return T


def place_prior_from_metrics(metrics_path) -> np.ndarray:
    """pi_L from the place training-window counts (results/place/metrics.json).

    `other` has no data, so it gets a small floor so the emission `q_L(other)/pi_L(other)` stays
    finite. Normalised to sum to 1.
    """
    d = json.loads(open(metrics_path).read())
    counts = d.get("class_counts_present", {})
    pi = np.zeros(N_PLACE, dtype=np.float64)
    for name, c in counts.items():
        pi[PLACES.index(name)] = float(c)
    total_present = pi.sum()
    # floor for `other` (unseen): 1% of the present mass, so it is plausible but rare.
    if pi[OTHER_INDEX] == 0:
        pi[OTHER_INDEX] = 0.01 * total_present
    pi = pi / pi.sum()
    return pi


def cooccurrence_uniform() -> np.ndarray:
    """C(a,l) with a weak/uniform Dirichlet(alpha=1) prior: no co-occurrence preference.

    No aligned activity+place data exists, so C is all ones (documented limitation). A future run
    with real aligned routines would replace this with learned, row-normalised co-occurrence.
    """
    return np.ones((N_ACT, N_PLACE), dtype=np.float64)


def build_transition(act_T: np.ndarray, place_T: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Full 25x25 transition T((a,l)->(a',l')) \\propto P(a'|a) P(l'|l) C(a',l'), row-normalised.

    Rule (section 5): if the new activity is `still`, changing place is near-impossible (epsilon).
    Returns the natural-log matrix (element [i][j] = log P(j|i)); zero rows map to -inf then uniform.
    """
    still_idx = ACTIVITIES.index("still")
    T = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for a in range(N_ACT):
        for l in range(N_PLACE):
            i = a * N_PLACE + l
            for ap in range(N_ACT):
                for lp in range(N_PLACE):
                    j = ap * N_PLACE + lp
                    p_place = place_T[l, lp]
                    if ap == still_idx and lp != l:
                        p_place = min(p_place, STILL_PLACE_EPS)
                    T[i, j] = act_T[a, ap] * p_place * C[ap, lp]
            row = T[i]
            s = row.sum()
            if s > 0:
                T[i] = row / s
            else:
                T[i] = 1.0 / N_STATES
    with np.errstate(divide="ignore"):
        log_T = np.where(T > 0, np.log(T), -np.inf)
    return log_T


def state_labels() -> list[str]:
    """The 25 joint-state labels in index order (activity*5 + place)."""
    return [f"{ACTIVITIES[s // N_PLACE]}_{PLACES[s % N_PLACE]}" for s in range(N_STATES)]


def learn_params(kappa: float, theta: float, k: int,
                 shl_npz=None, place_metrics=None, hop_s: float = HOP_S) -> tuple[HMMParams, dict]:
    """Learn the full HMM parameter set. Returns (HMMParams, provenance dict for the report)."""
    root = repo_root()
    if shl_npz is None:
        shl_npz = root / "data" / "interim" / "shl" / "train_Hand.npz"
    if place_metrics is None:
        place_metrics = root / "results" / "place" / "metrics.json"

    act = learn_activity_from_shl(shl_npz, hop_s=hop_s)
    place_T = place_transition()
    pi_L = place_prior_from_metrics(place_metrics)
    C = cooccurrence_uniform()
    log_T = build_transition(act.transition, place_T, C)

    params = HMMParams(
        states=state_labels(),
        log_transition=log_T,
        prior_activity=act.prior,
        prior_place=pi_L,
        kappa=kappa,
        theta=theta,
        k=k,
        hop_s=hop_s,
    )
    provenance = {
        "activity_transition": act.transition.tolist(),
        "activity_mean_dwell_s": act.mean_dwell_s.tolist(),
        "activity_prior_pi_A": act.prior.tolist(),
        "activity_prior_note": ("pi_A is ~uniform because the T4 SHL cache is class-balanced "
                                "(6 h/class); the q_A/pi_A emission ratio is thus un-reweighted for "
                                "activity. Faithful to the balanced training set, not a bug."),
        "activity_n_frames": act.n_frames,
        "place_transition_assumed": place_T.tolist(),
        "place_stay_prob": PLACE_STAY,
        "place_prior_pi_L": pi_L.tolist(),
        "cooccurrence": "uniform Dirichlet(alpha=1) - no aligned data (documented limitation)",
        "still_place_eps": STILL_PLACE_EPS,
        "hop_s": hop_s,
    }
    return params, provenance
