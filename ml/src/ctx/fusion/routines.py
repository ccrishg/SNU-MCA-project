"""Build the evaluation sequences.

Two kinds, clearly separated:

1. REAL place sequences. Each SNU recording is a single continuous visit to one true place with the
   windows in order (`window_index`). The leakage-free place OOF softmax probs come from
   results/place/oof_predictions.parquet (T9). We turn each per-window prob vector back into logits
   (log p) so it can feed the same softmax/emission path the app uses. These give the place-only
   temporal metrics (smoothing should cut spurious place switches).

2. SYNTHETIC joint routines. The data has NO aligned activity+place and NO multi-context routine, so
   joint routines are SYNTHESISED (deterministic, seeded, and labelled synthetic):
     - concatenate per-recording place OOF sequences in a plausible campus order (section 2 route),
       inserting short `other` transition stretches between places (so place changes pass through
       `other`, matching the HMM assumption);
     - draw an aligned activity sequence from the SHL activity transition model, biased so that the
       activity is plausible for the place (e.g. walking in `other` corridors, still in library);
     - convert the activity softmax (built from the SHL emission with a little noise) to logits.
   This is a known limitation already noted in the plan; the human must confirm it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctx.fusion.hmm import N_ACT, N_PLACE
from ctx.fusion.params import ActivityStats
from ctx.labels import ACTIVITIES, PLACES
from ctx.paths import repo_root

OTHER = PLACES.index("other")
PROB_COLS = [f"prob_{p}" for p in PLACES]
LOG_FLOOR = 1e-9  # clamp before log so a 0 prob does not become -inf logits


@dataclass
class Routine:
    """A per-hop evaluation sequence. `hops` is a list of (activity_logits[5], place_logits[5])."""

    name: str
    hops: list[tuple[np.ndarray, np.ndarray]]
    true_activity: np.ndarray  # [T] activity index, -1 if unknown (place-only real routines)
    true_place: np.ndarray     # [T] place index
    synthetic: bool


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """log of the clamped probability vector; feeding this through softmax(T=1) recovers `probs`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), LOG_FLOOR, None)
    return np.log(p)


def _flat_activity_logits(activity_idx: int, confidence: float = 6.0) -> np.ndarray:
    """One-hot-ish activity logits peaked on `activity_idx` (used for place-only real routines)."""
    v = np.zeros(N_ACT, dtype=np.float64)
    v[activity_idx] = confidence
    return v


def load_oof(oof_path=None) -> pd.DataFrame:
    if oof_path is None:
        oof_path = repo_root() / "results" / "place" / "oof_predictions.parquet"
    df = pd.read_parquet(oof_path)
    return df.sort_values(["group", "window_index"]).reset_index(drop=True)


def real_place_routines(df: pd.DataFrame) -> list[Routine]:
    """One routine per recording (group): true place constant, place logits = log OOF probs.

    Activity is unknown for the real data, so `true_activity` is -1 and the activity logits are a
    flat `still` peak (the place-only metrics ignore activity). These drive the place-only temporal
    comparison: how much each system reduces spurious place switches on a single-place visit.
    """
    routines: list[Routine] = []
    for group, sub in df.groupby("group"):
        sub = sub.sort_values("window_index")
        place_idx = PLACES.index(sub["true_place"].iloc[0])
        probs = sub[PROB_COLS].to_numpy(dtype=np.float64)
        hops = []
        for row in probs:
            hops.append((_flat_activity_logits(0), _probs_to_logits(row)))
        routines.append(Routine(
            name=group,
            hops=hops,
            true_activity=np.full(len(sub), -1, dtype=int),
            true_place=np.full(len(sub), place_idx, dtype=int),
            synthetic=False,
        ))
    return routines


# --- synthetic joint routines -------------------------------------------------

# A plausible campus order (section 2 route F): lecture -> cafeteria -> library -> parking, with
# short `other` (corridor/outside) stretches between places. Each place segment is taken from a real
# per-recording OOF sequence (so the place emissions are the real, leakage-free classifier outputs);
# the `other` stretches are synthetic low-confidence place emissions.
ROUTE_ORDER = ["lecture", "cafeteria", "library", "parking"]
OTHER_HOPS = 8  # ~20 s of corridor/outside between places at the 2.5 s hop

# Which activity is plausible where (used to bias the drawn activity sequence). Not learned - there
# is no aligned activity+place data; this is a documented modelling choice for the synthetic demo.
PLACE_ACTIVITY_BIAS = {
    "library": "still",
    "lecture": "still",
    "cafeteria": "still",
    "parking": "still",
    "other": "walking",  # corridors / outside between places
}


def _other_place_probs(rng: np.random.Generator) -> np.ndarray:
    """A low-confidence place softmax peaked on `other` (synthetic corridor emission)."""
    logits = rng.normal(0.0, 0.3, size=N_PLACE)
    logits[OTHER] += 2.5
    e = np.exp(logits - logits.max())
    return e / e.sum()


def _activity_logits_from_label(activity_idx: int, rng: np.random.Generator,
                                sharp: float = 4.0, noise: float = 0.8) -> np.ndarray:
    """Synthetic activity logits peaked on the true activity, with noise (a plausible classifier)."""
    v = rng.normal(0.0, noise, size=N_ACT)
    v[activity_idx] += sharp
    return v


def _draw_activity_sequence(length: int, place_seq: np.ndarray, act_stats: ActivityStats,
                            rng: np.random.Generator) -> np.ndarray:
    """Draw an activity index per hop from the SHL transition model, biased toward the place.

    Starts from the place-biased activity, then at each hop follows the SHL per-hop transition but
    mixes in a pull toward the place's plausible activity so the synthetic routine is coherent.
    """
    T = act_stats.transition
    seq = np.empty(length, dtype=int)
    bias_pull = 0.5
    for t in range(length):
        place_name = PLACES[place_seq[t]]
        biased = ACTIVITIES.index(PLACE_ACTIVITY_BIAS[place_name])
        if t == 0:
            seq[t] = biased
            continue
        base = T[seq[t - 1]].copy()
        pull = np.zeros(N_ACT)
        pull[biased] = 1.0
        p = (1 - bias_pull) * base + bias_pull * pull
        p = p / p.sum()
        seq[t] = rng.choice(N_ACT, p=p)
    return seq


def synthetic_joint_routines(df: pd.DataFrame, act_stats: ActivityStats,
                             n_routines: int = 4, seed: int = 10) -> list[Routine]:
    """Build `n_routines` deterministic synthetic joint routines (seeded).

    Each routine concatenates one real per-recording place segment per place in ROUTE_ORDER, with
    synthetic `other` stretches between them, then draws an aligned activity sequence from the SHL
    model. The place emissions inside a place segment are the REAL OOF probs; only the `other`
    stretches and the whole activity channel are synthetic.
    """
    rng = np.random.default_rng(seed)
    # group recordings by their true place so each routine can pick a different visit
    by_place: dict[str, list[str]] = {p: [] for p in PLACES}
    for group, sub in df.groupby("group"):
        by_place[sub["true_place"].iloc[0]].append(group)
    for p in by_place:
        by_place[p].sort()

    routines: list[Routine] = []
    for r in range(n_routines):
        hop_list: list[tuple[np.ndarray, np.ndarray]] = []
        true_place: list[int] = []
        # one `other` stretch before the first place too, so the routine starts in transit
        for _ in range(OTHER_HOPS):
            hop_list.append((np.zeros(N_ACT), _probs_to_logits(_other_place_probs(rng))))
            true_place.append(OTHER)
        for place_name in ROUTE_ORDER:
            cands = by_place.get(place_name, [])
            if not cands:
                continue
            group = cands[r % len(cands)]
            sub = df[df["group"] == group].sort_values("window_index")
            probs = sub[PROB_COLS].to_numpy(dtype=np.float64)
            pidx = PLACES.index(place_name)
            for row in probs:
                hop_list.append((np.zeros(N_ACT), _probs_to_logits(row)))
                true_place.append(pidx)
            for _ in range(OTHER_HOPS):
                hop_list.append((np.zeros(N_ACT), _probs_to_logits(_other_place_probs(rng))))
                true_place.append(OTHER)

        true_place_arr = np.asarray(true_place, dtype=int)
        act_seq = _draw_activity_sequence(len(true_place_arr), true_place_arr, act_stats, rng)
        # fill the activity logits now that the sequence is drawn
        hops: list[tuple[np.ndarray, np.ndarray]] = []
        for t, (_, place_logits) in enumerate(hop_list):
            a_logits = _activity_logits_from_label(act_seq[t], rng)
            hops.append((a_logits, place_logits))

        routines.append(Routine(
            name=f"synthetic_routine_{r}",
            hops=hops,
            true_activity=act_seq,
            true_place=true_place_arr,
            synthetic=True,
        ))
    return routines
