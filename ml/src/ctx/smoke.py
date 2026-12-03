"""Prueba de humo de la cadena PyTorch → Core ML (T3).

Convierte una CNN 1D mínima con la forma de entrada del modelo de actividad ([1, 6, 250]) a las
cuatro variantes y comprueba, en el Mac, el tamaño de cada una y su parecido con PyTorch.

Uso: make smoke
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

from ctx.coreml.export import export_variants, is_macos, package_size_bytes, predict
from ctx.paths import interim_dir


class TinyCNN(nn.Module):
    def __init__(self, c_in: int = 6, n_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(c_in, 32, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def run(n_test: int = 32) -> list[dict]:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = TinyCNN().eval()
    example = torch.randn(1, 6, 250)
    x = rng.normal(size=(n_test, 6, 250)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    paths = export_variants(model, example, interim_dir() / "smoke", "smoke", calibration=x[:16])
    rows = []
    for name, path in paths.items():
        out = predict(path, x)
        rows.append(
            {
                "variant": name,
                "size_kb": package_size_bytes(path) / 1024,
                "max_abs_diff": float(np.max(np.abs(out - ref))),
                "argmax_agree": float(np.mean(out.argmax(1) == ref.argmax(1))),
            }
        )
    return rows


def main() -> int:
    if not is_macos():
        print("La conversión y el predict de Core ML solo funcionan en macOS: se omite la prueba de humo.")
        return 0
    rows = run()
    print(f"{'variante':<8} {'tamaño (KB)':>11} {'max|Δ| vs torch':>16} {'argmax igual':>13}")
    for r in rows:
        print(f"{r['variant']:<8} {r['size_kb']:>11.1f} {r['max_abs_diff']:>16.2e} {r['argmax_agree']:>13.0%}")
    fp32 = next(r for r in rows if r["variant"] == "fp32")
    ok = fp32["max_abs_diff"] < 1e-4
    print("OK" if ok else "FALLO: fp32 no coincide con PyTorch")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
