"""PyTorch → Core ML con las cuatro variantes del estudio de cuantización (docs/PLAN.md, sección 5).

| Variante | Pesos | Cálculo | Cómo |
|---|---|---|---|
| `fp32` | float32 | float32 | `compute_precision=FLOAT32` (no puede ir al Neural Engine) |
| `fp16` | float16 | float16 | precisión por defecto de Core ML |
| `w8` | int8 por canal | float16 | `linear_quantize_weights` sobre `fp16` |
| `w8a8` | int8 | int8 | `linear_quantize_activations` (calibrado) + `linear_quantize_weights` |

Entrada `x` y salida `logits`, como fija el contrato de la sección 8. La conversión y el
`predict` de comprobación solo funcionan en macOS.
"""

from __future__ import annotations

import logging
import platform
import warnings
from pathlib import Path

import numpy as np

VARIANTS = ("fp32", "fp16", "w8", "w8a8")
WEIGHT_THRESHOLD = 100  # elementos: con el valor por defecto (2048) las capas pequeñas no se cuantizan


def is_macos() -> bool:
    return platform.system() == "Darwin"


def _ct():
    # coremltools avisa al importarse si scikit-learn es más nuevo que su conversor de sklearn,
    # que no usamos. Se silencia solo ese aviso.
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
    """Traza el modelo de PyTorch y lo convierte a un ML Program con target iOS18."""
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
    """`calibration`: array [n, ...] con ventanas de entrenamiento (unas 256) de la misma forma que `x`."""
    ct = _ct()
    act = ct.optimize.coreml.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")
    config = ct.optimize.coreml.OptimizationConfig(global_config=act)
    samples = [{"x": calibration[i : i + 1].astype(np.float32)} for i in range(len(calibration))]
    a8 = ct.optimize.coreml.experimental.linear_quantize_activations(mlmodel_fp16, config, samples)
    return ct.optimize.coreml.linear_quantize_weights(a8, config=_weight_config())


def export_variants(
    model,
    example,
    out_dir: Path,
    prefix: str,
    calibration: np.ndarray | None = None,
    variants: tuple[str, ...] = VARIANTS,
) -> dict[str, Path]:
    """Guarda `<prefix>_<variante>.mlpackage` en `out_dir` y devuelve sus rutas."""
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
            raise ValueError("w8a8 necesita ventanas de calibración")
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
    """Logits de un `.mlpackage` en el Mac para un lote `x` [n, ...] (una predicción por ventana)."""
    ct = _ct()
    m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, compute_units))
    out = [m.predict({"x": x[i : i + 1].astype(np.float32)})["logits"] for i in range(len(x))]
    return np.concatenate([np.asarray(o).reshape(1, -1) for o in out], axis=0)
