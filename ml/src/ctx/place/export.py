"""T9 (Cristina): export the place CNN to Core ML (fp32/fp16/w8/w8a8) and measure the table.

Reuses ctx.coreml.export.export_variants (the shared four-variant converter, docs/PLAN.md
section 5). For each variant we:

- save ios/ContextTunes/Resources/Models/place_<variant>.mlpackage;
- measure its on-disk size and its Mac accuracy / macro-F1 over the SNU windows, and the
  agreement of its predicted class with PyTorch (the section-8 parity contract);
- write results/quantization/place_mac.csv.

Also MERGE into the two shared artifacts without clobbering the activity entries (section 8):
- ml/artifacts/calibration.json -> obj["place"] = {variant: T}   (preserves obj["activity"])

The class order lives in ml/artifacts/labels.json; T6 already wrote both "activity" and "place"
there (PLACES), so we only re-assert "place" defensively.

Mac accuracy here is in-sample (the final model is trained on all recordings): it checks the
Core ML graph reproduces PyTorch, not generalisation (that is the LOSO/cross-phone number in
results/place/metrics.json). Conversion and predict only run on macOS.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ctx.coreml.export import VARIANTS, export_variants, is_macos, package_size_bytes, predict
from ctx.labels import PLACES
from ctx.place.model import PlaceCNN, example_input
from ctx.place.train import (
    WEIGHTS_DIR,
    accuracy,
    load_windows,
    macro_f1_present,
    predict_logits,
)
from ctx.paths import artifacts_dir, repo_root, results_dir

MODELS_DIR = repo_root() / "ios" / "ContextTunes" / "Resources" / "Models"


def load_trained() -> tuple[PlaceCNN, dict]:
    ckpt_path = WEIGHTS_DIR / "place_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"missing {ckpt_path}; run `make place` (T9) first.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PlaceCNN(ckpt["mean"], ckpt["std"])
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
    # labels.json: re-assert "place" without touching "activity".
    _merge_json(artifacts_dir() / "labels.json", "place", PLACES)
    # Temperature fit once on pooled OOF logits, reused per variant (same reasoning as activity:
    # fp32/fp16/w8 keep the fp32 logit scale; w8a8 rescales so its T is only approximate).
    _merge_json(artifacts_dir() / "calibration.json", "place",
                {v: round(float(temperature), 6) for v in variants})


def export(variants: tuple[str, ...], n_calib: int = 256) -> dict:
    if not is_macos():
        print("Core ML conversion only works on macOS: skipping T9 place export.")
        return {"skipped": True}

    model, ckpt = load_trained()
    temperature = float(ckpt.get("temperature", 1.0))

    data = load_windows()
    X, y = data["X"].astype(np.float32), data["y"]
    # Calibration windows for w8a8: spread across the set so all present classes are represented.
    calib = X[np.linspace(0, len(X) - 1, min(n_calib, len(X)), dtype=int)]

    dev = torch.device("cpu")
    ref_logits = predict_logits(model, X, dev)
    ref_pred = ref_logits.argmax(1)
    print(f"PyTorch (fp32 ref, in-sample): acc={accuracy(y, ref_pred):.3f} "
          f"macroF1={macro_f1_present(y, ref_pred):.3f} on {len(X)} windows")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths = export_variants(model, example_input(), MODELS_DIR, "place", calibration=calib,
                            variants=variants)

    rows = []
    for name, path in paths.items():
        pred = predict(path, X).argmax(1)
        rows.append({
            "variant": name,
            "size_kb": round(package_size_bytes(path) / 1024, 1),
            "accuracy": round(accuracy(y, pred), 4),
            "macro_f1": round(macro_f1_present(y, pred), 4),
            "argmax_agree_vs_pytorch": round(float((pred == ref_pred).mean()), 4),
            "path": str(path.relative_to(repo_root())),
        })
        print(f"  {name:<5} size={rows[-1]['size_kb']:>8} KB  acc={rows[-1]['accuracy']:.3f}  "
              f"macroF1={rows[-1]['macro_f1']:.3f}  agree={rows[-1]['argmax_agree_vs_pytorch']:.3f}")

    out_csv = results_dir() / "quantization" / "place_mac.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "size_kb", "accuracy", "macro_f1",
                                          "argmax_agree_vs_pytorch", "path"])
        w.writeheader()
        w.writerows(rows)

    write_artifacts(temperature, tuple(paths.keys()))
    print(f"\nWrote {out_csv}")
    print(f"Merged temperature into {artifacts_dir() / 'calibration.json'} under 'place' "
          f"(activity preserved)")
    print(f"Models in {MODELS_DIR}:")
    for name, path in paths.items():
        print(f"  place_{name}.mlpackage -> {path}")
    return {"rows": rows, "temperature": temperature,
            "paths": {k: str(v) for k, v in paths.items()}}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export place Core ML variants and measure them (T9).")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS),
                   help="subset of fp32 fp16 w8 w8a8 (cut w8a8 first if short on time)")
    args = p.parse_args(argv)
    result = export(tuple(args.variants))
    return 0 if not result.get("skipped") else 0


if __name__ == "__main__":
    sys.exit(main())
