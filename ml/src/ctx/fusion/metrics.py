"""Fusion metrics (docs/PLAN.md "Métricas", fusion block).

- accuracy and macro-F1 of the predicted joint state (and the place marginal on real routines);
- spurious switches per hour: a music change (a switch event) with no true context change within
  +/- 30 s;
- detection delay: at each true context change, the hops until the system first switches to reflect
  it; reported as median and P90, counted as a failure (censored at 120 s) if never detected.
"""

from __future__ import annotations

import numpy as np

from ctx.fusion.hmm import N_PLACE, N_STATES

SPURIOUS_WINDOW_S = 30.0
DETECTION_FAIL_S = 120.0


def macro_f1(true: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """Unweighted mean F1 over the classes that appear in `true` (present classes)."""
    true = np.asarray(true)
    pred = np.asarray(pred)
    f1s = []
    for c in range(n_classes):
        if not np.any(true == c):
            continue
        tp = int(np.sum((pred == c) & (true == c)))
        fp = int(np.sum((pred == c) & (true != c)))
        fn = int(np.sum((pred != c) & (true == c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def accuracy(true: np.ndarray, pred: np.ndarray) -> float:
    true = np.asarray(true)
    pred = np.asarray(pred)
    mask = true >= 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(pred[mask] == true[mask]))


def place_of(state_idx: np.ndarray) -> np.ndarray:
    """Place marginal index from a joint-state index (s % 5)."""
    return np.asarray(state_idx) % N_PLACE


def true_change_hops(truth: np.ndarray) -> list[int]:
    """Hop indices where the true label changes (a real context change)."""
    truth = np.asarray(truth)
    return [t for t in range(1, len(truth)) if truth[t] != truth[t - 1]]


def music_change_hops(switches: list[bool], states: np.ndarray,
                      drop_initial: bool = False) -> list[int]:
    """Hops where the *music actually changes* mood.

    The HMM gate fires once every k hops while confident, even inside one steady state, so a raw gate
    fire is not a music change by itself. The music changes only when a gate fire (or, for S0/S1, a
    state change) selects a state whose mood differs from the mood currently playing. We track the
    playing state across the sequence and record a change only when the gated target differs from it.
    For S0/S1 (no gate) every `switches[t]` already marks a state change, so this reduces to those.

    `drop_initial`: when True, the very first lock-on (player starting playback, nothing was playing)
    is not counted as a *switch*. Used for the spurious-switch count (starting playback is not a
    spurious change). Detection delay keeps it (drop_initial=False) so the first context can detect.
    """
    states = np.asarray(states)
    changes: list[int] = []
    playing = -1
    first = True
    for t, sw in enumerate(switches):
        if sw and states[t] != playing:
            if first and drop_initial:
                first = False
                playing = int(states[t])
                continue
            first = False
            changes.append(t)
            playing = int(states[t])
    return changes


def spurious_switches_per_hour(switches: list[bool], states: np.ndarray,
                               truth: np.ndarray, hop_s: float) -> float:
    """Music changes with no true context change within +/- SPURIOUS_WINDOW_S, scaled to per hour.

    A music change is a gated switch to a mood different from the one currently playing (see
    `music_change_hops`); true changes are compared on the place track `truth`.
    """
    truth = np.asarray(truth)
    changes = true_change_hops(truth)
    guard = int(round(SPURIOUS_WINDOW_S / hop_s))
    spurious = 0
    for t in music_change_hops(switches, states, drop_initial=True):
        near = any(abs(t - c) <= guard for c in changes)
        if not near:
            spurious += 1
    total_hours = (len(switches) * hop_s) / 3600.0
    if total_hours <= 0:
        return 0.0
    return spurious / total_hours


def detection_delays_s(switches: list[bool], states: np.ndarray,
                       truth: np.ndarray, hop_s: float) -> list[float]:
    """For each true context change, seconds until the first music change (to a new mood) at/after
    it, capped at the next true change. Never detected -> DETECTION_FAIL_S (censored).

    The detection is measured on the place track: the music change must land on the new true place
    (so flipping to the wrong mood does not count as detecting the change).
    """
    truth = np.asarray(truth)
    states = np.asarray(states)
    changes = true_change_hops(truth)
    change_hops = music_change_hops(switches, states)
    delays: list[float] = []
    for ci, c in enumerate(changes):
        next_c = changes[ci + 1] if ci + 1 < len(changes) else len(truth)
        target_place = truth[c] % N_PLACE
        found = [sh for sh in change_hops
                 if c <= sh < next_c and (states[sh] % N_PLACE) == target_place]
        if found:
            delays.append((found[0] - c) * hop_s)
        else:
            delays.append(DETECTION_FAIL_S)
    return delays


def summarise_system(name: str, result: dict, truth_joint: np.ndarray,
                     truth_place: np.ndarray, hop_s: float) -> dict:
    """Metrics for one system on one concatenated evaluation set."""
    pred = np.asarray(result["states"])
    switches = result["switches"]
    out = {
        "system": name,
        "joint_accuracy": accuracy(truth_joint, pred),
        "joint_macro_f1": macro_f1(truth_joint[truth_joint >= 0], pred[truth_joint >= 0], N_STATES)
        if np.any(truth_joint >= 0) else float("nan"),
        "place_accuracy": accuracy(truth_place, place_of(pred)),
        "place_macro_f1": macro_f1(truth_place, place_of(pred), N_PLACE),
        "spurious_switches_per_hour": spurious_switches_per_hour(switches, pred, truth_place, hop_s),
        "n_music_changes": len(music_change_hops(switches, pred)),
        "n_gate_fires": int(sum(switches)),
    }
    return out


def aggregate_delays(all_delays: list[float]) -> dict:
    if not all_delays:
        return {"median_s": float("nan"), "p90_s": float("nan"), "n": 0, "n_failed": 0}
    arr = np.asarray(all_delays, dtype=float)
    return {
        "median_s": float(np.median(arr)),
        "p90_s": float(np.percentile(arr, 90)),
        "n": int(arr.size),
        "n_failed": int(np.sum(arr >= DETECTION_FAIL_S)),
    }
