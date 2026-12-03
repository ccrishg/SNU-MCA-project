"""User simulator and regret comparison (T11, docs/PLAN.md section 5 "LinUCB" + metrics).

A simulated user has hidden mood preferences that differ from the onboarding LUT on ~30% of the
joint states, and change on day 6 (another ~20%). At each decision the policy picks a mood given the
current belief; the user skips with prob 0.8 if the mood is not the preferred one and 0.1 if it is,
and gives a like with prob 0.2 when the mood is right. Reward follows the plan: early skip -> 0,
listen-through/like -> 1. We compare the static LUT, epsilon-greedy and LinUCB over many seeds on:
cumulative regret, skip rate per day, and days to recover after the day-6 change.

Contexts are the real S3 beliefs from results/fusion/beliefs_S3.parquet when available, else one-hot
beliefs over random joint states.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ctx.labels import MOODS
from ctx.playback.linucb import LinUCB, context_vector
from ctx.playback.onboarding import default_lut
from ctx.paths import artifacts_dir, repo_root, results_dir

N_STATES = 25
DECISIONS_PER_DAY = 40
N_DAYS = 10
CHANGE_DAY = 6


def _load_beliefs() -> np.ndarray:
    path = results_dir() / "fusion" / "beliefs_S3.parquet"
    if path.exists():
        import pandas as pd

        df = pd.read_parquet(path)
        cols = [c for c in df.columns if c.startswith("b") and c[1:].isdigit()]
        if len(cols) == N_STATES:
            return df[sorted(cols, key=lambda c: int(c[1:]))].to_numpy(np.float64)
    return np.eye(N_STATES)  # fallback: pure states


def make_preferences(rng: np.random.Generator, base: list[int], frac: float) -> list[int]:
    pref = list(base)
    idx = rng.choice(N_STATES, size=int(frac * N_STATES), replace=False)
    for i in idx:
        pref[i] = int(rng.integers(len(MOODS)))
    return pref


def simulate(policy: str, seed: int, beliefs: np.ndarray, lut: list[int]) -> dict:
    rng = np.random.default_rng(seed)
    pref = make_preferences(rng, lut, 0.30)
    pref_after = make_preferences(rng, pref, 0.20)

    if policy == "linucb":
        bandit = LinUCB(alpha=0.3, prior_lut=lut)
    elif policy == "egreedy":
        bandit = LinUCB(alpha=0.0, prior_lut=lut)
    elif policy == "lut":
        bandit = None
    else:
        raise ValueError(f"unknown policy: {policy!r}")
    regret = 0.0
    cum_regret, skip_rate = [], []
    recovered_day = None

    for day in range(N_DAYS):
        prefs = pref if day < CHANGE_DAY else pref_after
        skips = 0
        day_regret0 = regret
        for _ in range(DECISIONS_PER_DAY):
            s = int(rng.integers(N_STATES))
            belief = beliefs[rng.integers(len(beliefs))] if beliefs.shape[0] > N_STATES else beliefs[s]
            x = context_vector(belief)
            true_state = int(np.argmax(belief))
            want = prefs[true_state]

            if policy == "lut":
                arm = lut[true_state]
            elif policy == "egreedy":
                arm = int(rng.integers(len(MOODS))) if rng.random() < 0.1 else int(np.argmax(bandit.scores(x)))
            else:
                arm = int(np.argmax(bandit.scores(x)))

            right = arm == want
            skip = rng.random() < (0.1 if right else 0.8)
            like = (not skip) and right and rng.random() < 0.2
            reward = 0.0 if skip else 1.0
            if like:
                reward = 1.0
            if policy in ("linucb", "egreedy"):
                bandit.update(arm, x, reward)
            regret += 0 if right else 1
            skips += int(skip)
        cum_regret.append(regret)
        skip_rate.append(skips / DECISIONS_PER_DAY)
        if day >= CHANGE_DAY and recovered_day is None and skip_rate[-1] <= 0.3:
            recovered_day = day - CHANGE_DAY

    # `recovered` is False when the policy never dropped back to <=0.3 skip rate after the change
    # (e.g. the static LUT, which cannot adapt). Reporting this avoids survivorship bias.
    return {"cum_regret": cum_regret, "skip_rate": skip_rate,
            "final_regret": regret, "recover_days": recovered_day,
            "recovered": recovered_day is not None}


def run(seeds: int = 30, plot: bool = True) -> dict:
    beliefs = _load_beliefs()
    lut = default_lut()
    policies = ["lut", "egreedy", "linucb"]
    agg = {p: {"final_regret": [], "skip_rate": [], "recover": [], "recovered": []} for p in policies}
    for p in policies:
        for s in range(seeds):
            r = simulate(p, s, beliefs, lut)
            agg[p]["final_regret"].append(r["final_regret"])
            agg[p]["skip_rate"].append(r["skip_rate"])
            agg[p]["recovered"].append(r["recovered"])
            if r["recover_days"] is not None:
                agg[p]["recover"].append(r["recover_days"])
    summary = {
        p: {
            "final_regret_mean": float(np.mean(agg[p]["final_regret"])),
            "final_regret_std": float(np.std(agg[p]["final_regret"])),
            "skip_rate_last_day": float(np.mean([s[-1] for s in agg[p]["skip_rate"]])),
            # fraction of seeds that recovered (skip rate back <=0.3) after the day-6 change,
            # and the median days-to-recover AMONG those that did (None if none recovered).
            "recover_rate": float(np.mean(agg[p]["recovered"])),
            "recover_days_median_if_recovered": (
                float(np.median(agg[p]["recover"])) if agg[p]["recover"] else None),
        }
        for p in policies
    }
    out = results_dir() / "playback"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        for p in policies:
            curves = np.array([simulate(p, s, beliefs, lut)["cum_regret"] for s in range(seeds)])
            m = curves.mean(axis=0)
            ax.plot(range(1, N_DAYS + 1), m, marker="o", label=p)
        ax.axvline(CHANGE_DAY + 0.5, color="0.6", ls="--", label="preference change")
        ax.set_xlabel("day")
        ax.set_ylabel("cumulative regret (wrong-mood decisions)")
        ax.set_title("Playback policy regret (mean over seeds)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "regret.png", dpi=110)
        plt.close(fig)
    return summary


def export_artifacts() -> list[Path]:
    from ctx.playback.onboarding import onboarding_config

    art = artifacts_dir()
    art.mkdir(parents=True, exist_ok=True)
    cfg = {"moods": MOODS, "alpha_ucb": 0.3, "lambda": 1.0, "n0": 2.0,
           "skip_threshold_s": 30.0, "listen_fraction": 0.8}
    (art / "bandit_config.json").write_text(json.dumps(cfg, indent=2))
    (art / "onboarding_default.json").write_text(json.dumps(onboarding_config(), indent=2))
    return [art / "bandit_config.json", art / "onboarding_default.json"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Bandit user simulation (T11)")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)
    export_artifacts()
    summary = run(seeds=args.seeds, plot=not args.no_plot)
    print(json.dumps(summary, indent=2))
    lut_regret = summary["lut"]["final_regret_mean"]
    ucb_regret = summary["linucb"]["final_regret_mean"]
    print(f"\nLinUCB final regret {ucb_regret:.1f} vs static LUT {lut_regret:.1f} "
          f"({'better' if ucb_regret < lut_regret else 'worse'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
