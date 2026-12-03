"""`make fusion` driver (T10).

Learns the HMM parameters, picks kappa/theta/k by a small sweep on the synthetic joint routines,
evaluates S0..S3 on the real place sequences and the synthetic joint routines, and writes:
  - ml/artifacts/fusion_params.json            (section 8 contract)
  - results/fusion/metrics.json                (S0..S3 table + provenance + real/synthetic split)
  - results/fusion/beliefs_S3.parquet          (per-hop S3 belief, consumed by T11)
  - results/fusion/timeline.png                (truth vs S0 vs S3 - the headline figure)
  - ios/.../Fixtures/hmm_*.json                (golden vectors for the Swift ContextHMM, 1e-6)

Everything is seeded and deterministic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ctx.fusion import fixtures as fx
from ctx.fusion.hmm import (
    HMMParams,
    run_s0,
    run_s1,
    run_s2,
    run_s3,
)
from ctx.fusion.metrics import (
    aggregate_delays,
    detection_delays_s,
    place_of,
    summarise_system,
)
from ctx.fusion.params import HOP_S, learn_params
from ctx.fusion.routines import (
    load_oof,
    real_place_routines,
    synthetic_joint_routines,
)
from ctx.labels import ACTIVITIES, PLACES
from ctx.paths import artifacts_dir, repo_root, results_dir

N_PLACE = len(PLACES)


def _joint(a_idx: np.ndarray, l_idx: np.ndarray) -> np.ndarray:
    """Joint-state index from aligned activity/place index arrays (activity*5 + place)."""
    a_idx = np.asarray(a_idx)
    l_idx = np.asarray(l_idx)
    out = np.where(a_idx >= 0, a_idx * N_PLACE + l_idx, -1)
    return out


def _temps(calibration: dict) -> tuple[float, float]:
    ta = float(calibration["activity"]["fp32"])
    tp = float(calibration["place"]["fp32"])
    return ta, tp


def evaluate(routines, params: HMMParams, temp_a: float, temp_l: float,
             place_only: bool) -> dict:
    """Run S0..S3 over a list of routines, concatenating per-system results and truth.

    place_only=True means activity truth is unknown (real routines): the joint metrics are skipped
    and only the place-marginal metrics count.
    """
    cat_truth_joint: list[int] = []
    cat_truth_place: list[int] = []
    per_system_states = {s: [] for s in ("S0", "S1", "S2", "S3")}
    per_system_switch = {s: [] for s in ("S0", "S1", "S2", "S3")}
    per_system_delays = {s: [] for s in ("S0", "S1", "S2", "S3")}
    beliefs_s3: list[np.ndarray] = []

    for rt in routines:
        truth_place = rt.true_place
        truth_joint = _joint(rt.true_activity, rt.true_place) if not place_only \
            else np.full(len(truth_place), -1, dtype=int)

        res = {
            "S0": run_s0(rt.hops, temp_a, temp_l),
            "S1": run_s1(rt.hops, params.k, temp_a, temp_l),
            "S2": run_s2(rt.hops, params),
            "S3": run_s3(rt.hops, params, temp_a, temp_l),
        }
        cat_truth_joint.extend(truth_joint.tolist())
        cat_truth_place.extend(truth_place.tolist())
        for s in res:
            per_system_states[s].extend(res[s]["states"])
            per_system_switch[s].extend(res[s]["switches"])
            # detection delay is measured per routine on the place truth (real context changes)
            per_system_delays[s].extend(
                detection_delays_s(res[s]["switches"], np.asarray(res[s]["states"]),
                                   truth_place, params.hop_s))
        beliefs_s3.append(res["S3"]["beliefs"])

    cat_truth_joint = np.asarray(cat_truth_joint)
    cat_truth_place = np.asarray(cat_truth_place)

    summary = {}
    for s in ("S0", "S1", "S2", "S3"):
        base = summarise_system(
            s,
            {"states": per_system_states[s], "switches": per_system_switch[s]},
            cat_truth_joint, cat_truth_place, params.hop_s)
        base["detection_delay"] = aggregate_delays(per_system_delays[s])
        summary[s] = base

    return {
        "summary": summary,
        "beliefs_s3": beliefs_s3,
        "states": per_system_states,
        "switches": per_system_switch,
        "truth_place": cat_truth_place,
    }


def sweep(routines, base_params: HMMParams, temp_a: float, temp_l: float) -> tuple[float, float, int, list]:
    """Small grid over kappa/theta/k on the synthetic joint routines.

    Objective: maximise place accuracy, then minimise spurious switches per hour, then minimise
    median detection delay. Deterministic given the seeded routines.
    """
    kappas = [0.5, 1.0, 1.5, 2.0]
    thetas = [0.5, 0.6, 0.7, 0.8]
    ks = [2, 3, 4]
    trials = []
    best = None
    for kappa in kappas:
        for theta in thetas:
            for k in ks:
                p = HMMParams(states=base_params.states,
                              log_transition=base_params.log_transition,
                              prior_activity=base_params.prior_activity,
                              prior_place=base_params.prior_place,
                              kappa=kappa, theta=theta, k=k, hop_s=base_params.hop_s)
                ev = evaluate(routines, p, temp_a, temp_l, place_only=False)
                s3 = ev["summary"]["S3"]
                score = (s3["place_accuracy"],
                         -s3["spurious_switches_per_hour"],
                         -s3["detection_delay"]["median_s"])
                trials.append({"kappa": kappa, "theta": theta, "k": k,
                               "place_accuracy": s3["place_accuracy"],
                               "spurious_per_hour": s3["spurious_switches_per_hour"],
                               "delay_median_s": s3["detection_delay"]["median_s"]})
                if best is None or score > best[0]:
                    best = (score, kappa, theta, k)
    return best[1], best[2], best[3], trials


def write_timeline(real_eval: dict, synth_eval: dict, synth_routines, out_png: Path) -> None:
    """Headline figure: truth vs S0 vs S3 place track on the first synthetic routine, plus a real
    single-place visit panel. Uses matplotlib with the Agg backend (no display)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # first synthetic routine timeline from the per-routine S0/S3 states
    rt = synth_routines[0]
    hop_s = HOP_S
    # recompute per-routine so the figure is a single routine, not the concatenation
    from ctx.fusion.hmm import run_s0 as _s0, run_s3 as _s3
    params = synth_eval["_params"]
    temp_a, temp_l = synth_eval["_temps"]
    s0 = _s0(rt.hops, temp_a, temp_l)
    s3 = _s3(rt.hops, params, temp_a, temp_l)
    t = np.arange(len(rt.true_place)) * hop_s

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), constrained_layout=True)
    ax = axes[0]
    ax.step(t, rt.true_place, where="post", label="truth (place)", linewidth=2.2, color="black")
    ax.step(t, place_of(np.asarray(s0["states"])), where="post", label="S0 (LUT)",
            linewidth=1.2, alpha=0.8, color="tab:orange")
    ax.step(t, place_of(np.asarray(s3["states"])), where="post", label="S3 (HMM+gate)",
            linewidth=1.6, alpha=0.9, color="tab:blue")
    for tt, sw in zip(t, s3["switches"]):
        if sw:
            ax.axvline(tt, color="tab:blue", alpha=0.25, linewidth=1.0)
    ax.set_yticks(range(N_PLACE))
    ax.set_yticklabels(PLACES)
    ax.set_xlabel("time (s)")
    ax.set_title(f"Synthetic joint routine (place track): {rt.name}  — synthetic activity+place")
    ax.legend(loc="upper right", fontsize=8)

    # real single-place panel: show S0 vs S3 on a real visit (place argmax jitter vs smoothing)
    ax2 = axes[1]
    real_rt = synth_eval["_first_real"]
    s0r = _s0(real_rt.hops, temp_a, temp_l)
    s3r = _s3(real_rt.hops, params, temp_a, temp_l)
    tr = np.arange(len(real_rt.true_place)) * hop_s
    ax2.step(tr, real_rt.true_place, where="post", label="truth (place)", linewidth=2.2, color="black")
    ax2.step(tr, place_of(np.asarray(s0r["states"])), where="post", label="S0 (LUT)",
             linewidth=1.2, alpha=0.8, color="tab:orange")
    ax2.step(tr, place_of(np.asarray(s3r["states"])), where="post", label="S3 (HMM+gate)",
             linewidth=1.6, alpha=0.9, color="tab:blue")
    ax2.set_yticks(range(N_PLACE))
    ax2.set_yticklabels(PLACES)
    ax2.set_xlabel("time (s)")
    ax2.set_title(f"Real single-place visit (place track): {real_rt.name}  — real data")
    ax2.legend(loc="upper right", fontsize=8)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def write_beliefs_parquet(synth_routines, synth_eval: dict, out_path: Path) -> None:
    """Per-hop S3 belief over the 25 joint states, for T11 (LinUCB context)."""
    import pandas as pd
    from ctx.fusion.hmm import run_s3 as _s3
    params = synth_eval["_params"]
    temp_a, temp_l = synth_eval["_temps"]
    rows = []
    for rt in synth_routines:
        res = _s3(rt.hops, params, temp_a, temp_l)
        beliefs = res["beliefs"]
        for t in range(len(rt.true_place)):
            row = {
                "routine": rt.name,
                "hop": t,
                "synthetic": rt.synthetic,
                "true_activity": int(rt.true_activity[t]),
                "true_place": int(rt.true_place[t]),
                "argmax_state": int(np.argmax(beliefs[t])),
                "should_switch": bool(res["switches"][t]),
            }
            for s in range(beliefs.shape[1]):
                row[f"b{s}"] = float(beliefs[t, s])
            rows.append(row)
    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T10 HMM fusion")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--no-sweep", action="store_true", help="use default kappa/theta/k")
    args = ap.parse_args(argv)

    root = repo_root()
    calibration = json.loads((artifacts_dir() / "calibration.json").read_text())
    temp_a, temp_l = _temps(calibration)

    df = load_oof()
    # base params (kappa/theta/k are placeholders; the sweep overwrites them)
    base_params, provenance = learn_params(kappa=1.0, theta=0.6, k=3)

    act_stats_T = base_params.log_transition  # not used directly; re-learn stats for routines
    from ctx.fusion.params import learn_activity_from_shl
    act_stats = learn_activity_from_shl(root / "data" / "interim" / "shl" / "train_Hand.npz")

    real_routines = real_place_routines(df)
    synth_routines = synthetic_joint_routines(df, act_stats, n_routines=4, seed=args.seed)

    if args.no_sweep:
        kappa, theta, k, trials = 1.5, 0.6, 3, []
    else:
        kappa, theta, k, trials = sweep(synth_routines, base_params, temp_a, temp_l)

    params = HMMParams(states=base_params.states, log_transition=base_params.log_transition,
                       prior_activity=base_params.prior_activity, prior_place=base_params.prior_place,
                       kappa=kappa, theta=theta, k=k, hop_s=base_params.hop_s)

    # evaluate
    real_eval = evaluate(real_routines, params, temp_a, temp_l, place_only=True)
    synth_eval = evaluate(synth_routines, params, temp_a, temp_l, place_only=False)
    synth_eval["_params"] = params
    synth_eval["_temps"] = (temp_a, temp_l)
    synth_eval["_first_real"] = real_routines[0]

    # export fusion_params.json
    params_path = artifacts_dir() / "fusion_params.json"
    params_path.write_text(json.dumps(params.to_json(), indent=2) + "\n")

    # metrics.json
    metrics = {
        "note": (
            "T10 fusion. REAL: place-only temporal metrics on the per-recording OOF sequences "
            "(each recording is one continuous single-place visit; no activity labels, no aligned "
            "activity+place, no `other` recorded). SYNTHETIC: joint activity+place routines are "
            "synthesised (seeded, deterministic) by concatenating real place OOF segments in a "
            "plausible campus order with `other` transition stretches, and drawing an aligned "
            "activity sequence from the SHL transition model. Joint accuracy/macro-F1 and detection "
            "delay on the joint track are therefore on SYNTHETIC routines; place metrics on the real "
            "routines are the real result. Co-occurrence C is a uniform Dirichlet(1) prior (no "
            "aligned data). Place models: fp32 only here (w8 place logits not cached by T9; the "
            "pipeline is variant-agnostic and would run w8 the same way). The human must confirm the "
            "synthetic-routine design and the uniform co-occurrence prior."
        ),
        "hop_s": params.hop_s,
        "temperatures_fp32": {"activity": temp_a, "place": temp_l},
        "chosen": {"kappa": kappa, "theta": theta, "k": k},
        "sweep_trials": trials,
        "real_place_only": {s: real_eval["summary"][s] for s in ("S0", "S1", "S2", "S3")},
        "synthetic_joint": {s: synth_eval["summary"][s] for s in ("S0", "S1", "S2", "S3")},
        "provenance": provenance,
        "systems": {
            "S0": "LUT over per-window argmax (M1 baseline)",
            "S1": "k-window majority vote",
            "S2": "uncalibrated HMM (T=1, kappa=1)",
            "S3": "calibrated HMM + gate",
        },
    }
    metrics_path = results_dir() / "fusion" / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    # beliefs_S3.parquet + timeline.png
    write_beliefs_parquet(synth_routines, synth_eval, results_dir() / "fusion" / "beliefs_S3.parquet")
    write_timeline(real_eval, synth_eval, synth_routines, results_dir() / "fusion" / "timeline.png")

    # golden fixtures for the Swift ContextHMM
    fx.write_fixtures(params, temp_a, temp_l)

    # console summary
    print(f"chosen kappa={kappa} theta={theta} k={k} hop_s={params.hop_s}")
    print("\nSYNTHETIC joint routines (joint accuracy / macro-F1 / spurious per h / delay median s):")
    for s in ("S0", "S1", "S2", "S3"):
        m = synth_eval["summary"][s]
        print(f"  {s}: acc={m['joint_accuracy']:.3f} f1={m['joint_macro_f1']:.3f} "
              f"spur/h={m['spurious_switches_per_hour']:.2f} "
              f"delay_med={m['detection_delay']['median_s']:.1f}s")
    print("\nREAL place-only (place accuracy / macro-F1 / spurious per h):")
    for s in ("S0", "S1", "S2", "S3"):
        m = real_eval["summary"][s]
        print(f"  {s}: acc={m['place_accuracy']:.3f} f1={m['place_macro_f1']:.3f} "
              f"spur/h={m['spurious_switches_per_hour']:.2f}")
    print(f"\nWrote {params_path}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {results_dir() / 'fusion' / 'beliefs_S3.parquet'}")
    print(f"Wrote {results_dir() / 'fusion' / 'timeline.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
