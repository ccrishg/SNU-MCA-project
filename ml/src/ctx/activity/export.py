"""T6: export the activity CNN to Core ML (fp32/fp16/w8/w8a8) and measure the quantization table.

Reuses ctx.coreml.export.export_variants (the shared converter with the four variants from
docs/PLAN.md section 5). For each variant we:

- save ios/ContextTunes/Resources/Models/activity_<variant>.mlpackage;
- measure its on-disk size and its Mac accuracy / macro-F1 against the held-out User1 windows,
  and the agreement of its predicted class with PyTorch (the section-8 parity contract);
- write results/quantization/activity_mac.csv.

Also writes the two shared artifacts (section 8 contract):
- ml/artifacts/labels.json     -> {"activity": [...class order...], "place": [...]}  (merged, not clobbered)
- ml/artifacts/calibration.json -> {"activity": {variant: T}, "place": {...}}         (merged)

The trained weights come from data/interim/activity/activity_model.pt (written by ctx.activity.train).
Conversion and predict only run on macOS; off macOS this prints a clear skip.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ctx.activity.model import ActivityCNN, example_input
from ctx.activity.train import (
    load_cache,
    macro_f1,
    predict_logits,
    stratified_contiguous_folds,
    WEIGHTS_DIR,
)
from ctx.coreml.export import VARIANTS, export_variants, is_macos, package_size_bytes, predict
from ctx.labels import ACTIVITIES
from ctx.paths import artifacts_dir, repo_root, results_dir, interim_dir

MODELS_DIR = repo_root() / "ios" / "ContextTunes" / "Resources" / "Models"


def load_trained() -> tuple[ActivityCNN, dict]:
    ckpt_path = WEIGHTS_DIR / "activity_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"missing {ckpt_path}; run `make activity` (T5) first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ActivityCNN(ckpt["mean"], ckpt["std"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _merge_json(path: Path, key: str, value) -> dict:
    """Read a JSON object (or {}), set obj[key]=value, write it back. Does not clobber siblings."""
    obj = {}
    if path.is_file():
        try:
            obj = json.loads(path.read_text())
        except json.JSONDecodeError:
            obj = {}
    obj[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    return obj


def write_artifacts(temperature: float, variants: tuple[str, ...]) -> None:
    _merge_json(artifacts_dir() / "labels.json", "activity", ACTIVITIES)
    # The temperature is fit once on fp32 logits and reused per variant. fp16/w8 keep the fp32
    # logit scale (argmax agreement >= 0.996), so the same T is correct for the deployable
    # variants. w8a8 rescales its logits, so its T is only approximate; w8a8 is the "cut first"
    # variant in the plan and is not the deployment target, so this is acceptable.
    _merge_json(artifacts_dir() / "calibration.json", "activity",
                {v: round(float(temperature), 6) for v in variants})


def export(variants: tuple[str, ...], n_calib: int = 256) -> dict:
    if not is_macos():
        print("Core ML conversion only works on macOS: skipping T6 export.")
        return {"skipped": True}

    model, ckpt = load_trained()
    temperature = float(ckpt.get("temperature", 1.0))

    data = load_cache("train", "Hand")
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int64)
    # Evaluate on a stratified held-out block (every class represented) so the per-variant
    # macro-F1 is meaningful, not dominated by whatever class sits at the archive tail.
    eval_idx = stratified_contiguous_folds(y, 5)[-1]
    Xe, ye = X[eval_idx], y[eval_idx]
    # Calibration windows for w8a8: spread across the set so all classes are represented.
    calib = X[np.linspace(0, len(X) - 1, min(n_calib, len(X)), dtype=int)]

    dev = torch.device("cpu")
    ref_logits = predict_logits(model, Xe, dev)
    ref_pred = ref_logits.argmax(1)
    ref_acc = float((ref_pred == ye).mean())
    ref_f1 = macro_f1(ye, ref_pred)
    print(f"PyTorch (fp32 ref): acc={ref_acc:.3f} macroF1={ref_f1:.3f} on {len(Xe)} windows")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    example = example_input()
    paths = export_variants(model, example, MODELS_DIR, "activity", calibration=calib,
                            variants=variants)

    rows = []
    for name, path in paths.items():
        out = predict(path, Xe)
        pred = out.argmax(1)
        rows.append({
            "variant": name,
            "size_kb": round(package_size_bytes(path) / 1024, 1),
            "accuracy": round(float((pred == ye).mean()), 4),
            "macro_f1": round(macro_f1(ye, pred), 4),
            "argmax_agree_vs_pytorch": round(float((pred == ref_pred).mean()), 4),
            "path": str(path.relative_to(repo_root())),
        })
        print(f"  {name:<5} size={rows[-1]['size_kb']:>8} KB  acc={rows[-1]['accuracy']:.3f}  "
              f"macroF1={rows[-1]['macro_f1']:.3f}  agree={rows[-1]['argmax_agree_vs_pytorch']:.3f}")

    out_csv = results_dir() / "quantization" / "activity_mac.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "size_kb", "accuracy", "macro_f1",
                                          "argmax_agree_vs_pytorch", "path"])
        w.writeheader()
        w.writerows(rows)

    write_artifacts(temperature, tuple(paths.keys()))
    print(f"\nWrote {out_csv}")
    print(f"Wrote {artifacts_dir() / 'labels.json'} and {artifacts_dir() / 'calibration.json'}")
    print(f"Models in {MODELS_DIR}:")
    for name, path in paths.items():
        print(f"  activity_{name}.mlpackage -> {path}")
    return {"rows": rows, "ref_accuracy": ref_acc, "ref_macro_f1": ref_f1,
            "temperature": temperature, "paths": {k: str(v) for k, v in paths.items()}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export activity Core ML variants and measure them (T6).")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS),
                   help="subset of fp32 fp16 w8 w8a8 (cut w8a8 first if short on time)")
    args = p.parse_args(argv)
    result = export(tuple(args.variants))
    if result.get("skipped"):
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
