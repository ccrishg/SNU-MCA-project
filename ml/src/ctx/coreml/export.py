"""PyTorch → Core ML with the four variants of the quantization study (docs/PLAN.md, section 5).

| Variant | Weights | Compute | How |
|---|---|---|---|
| `fp32` | float32 | float32 | `compute_precision=FLOAT32` (cannot run on the Neural Engine) |
| `fp16` | float16 | float16 | Core ML default precision |
| `w8` | int8 per channel | float16 | `linear_quantize_weights` on top of `fp16` |
| `w8a8` | int8 | int8 | `linear_quantize_activations` (calibrated) + `linear_quantize_weights` |

Input `x` and output `logits`, as fixed by the section 8 contract. The conversion and the
check `predict` only work on macOS.
"""

from __future__ import annotations

import logging
import platform
import warnings
from pathlib import Path

import numpy as np

VARIANTS = ("fp32", "fp16", "w8", "w8a8")
WEIGHT_THRESHOLD = 100  # elements: with the default (2048) small layers are not quantized


def is_macos() -> bool:
    return platform.system() == "Darwin"


def _ct():
    # coremltools warns on import if scikit-learn is newer than its sklearn converter,
    # which we do not use. Only that warning is silenced.
    logging.getLogger("coremltools").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import coremltools as ct
    return ct


def package_size_bytes(path: Path) -> int:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def convert(model, example, precision: str = "fp16"):
    """Traces the PyTorch model and converts it to an ML Program targeting iOS18."""
    import torch

    ct = _ct()
    model = model.eval()
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=tuple(example.shape), dtype=np.float32)],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32 if precision == "fp32" else ct.precision.FLOAT16,
    )


def _weight_config():
    ct = _ct()
    op = ct.optimize.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", granularity="per_channel", weight_threshold=WEIGHT_THRESHOLD
    )
    return ct.optimize.coreml.OptimizationConfig(global_config=op)


def quantize_w8(mlmodel_fp16):
    ct = _ct()
    return ct.optimize.coreml.linear_quantize_weights(mlmodel_fp16, config=_weight_config())


def quantize_w8a8(mlmodel_fp16, calibration: np.ndarray):
    """`calibration`: array [n, ...] with training windows (around 256) of the same shape as `x`."""
    ct = _ct()
    act = ct.optimize.coreml.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")
    config = ct.optimize.coreml.OptimizationConfig(global_config=act)
    samples = [{"x": calibration[i : i + 1].astype(np.float32)} for i in range(len(calibration))]
    a8 = ct.optimize.coreml.linear_quantize_activations(mlmodel_fp16, config, samples)
    return ct.optimize.coreml.linear_quantize_weights(a8, config=_weight_config())


def export_variants(
    model,
    example,
    out_dir: Path,
    prefix: str,
    calibration: np.ndarray | None = None,
    variants: tuple[str, ...] = VARIANTS,
) -> dict[str, Path]:
    """Saves `<prefix>_<variant>.mlpackage` in `out_dir` and returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models = {}
    if "fp32" in variants:
        models["fp32"] = convert(model, example, "fp32")
    fp16 = convert(model, example, "fp16")
    if "fp16" in variants:
        models["fp16"] = fp16
    if "w8" in variants:
        models["w8"] = quantize_w8(fp16)
    if "w8a8" in variants:
        if calibration is None:
            raise ValueError("w8a8 needs calibration windows")
        models["w8a8"] = quantize_w8a8(fp16, calibration)
    paths = {}
    for name, m in models.items():
        m.short_description = f"{prefix} ({name})"
        path = out_dir / f"{prefix}_{name}.mlpackage"
        if path.exists():
            import shutil

            shutil.rmtree(path)
        m.save(str(path))
        paths[name] = path
    return paths


def predict(path: Path, x: np.ndarray, compute_units: str = "CPU_ONLY") -> np.ndarray:
    """Logits of a `.mlpackage` on the Mac for a batch `x` [n, ...] (one prediction per window)."""
    ct = _ct()
    m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, compute_units))
    out = [m.predict({"x": x[i : i + 1].astype(np.float32)})["logits"] for i in range(len(x))]
    return np.concatenate([np.asarray(o).reshape(1, -1) for o in out], axis=0)
