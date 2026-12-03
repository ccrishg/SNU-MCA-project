"""1D-CNN for place recognition from the magnetic fingerprint (docs/PLAN.md, section 5).

Architecture (place net, section 5): two Conv1d blocks (16, 32 channels; kernel 5) with BatchNorm
and ReLU, global average pooling, and a 5-way linear head. Input standardisation (per-channel mean
and std measured on the training fold only) is baked in as the first layer, so the exported Core ML
graph is self-contained and the Swift side only computes the (B_v, B_h, |B|) features, not the
normalisation.

Contract (section 8): input `x` is [1, 3, 100] float32, output `logits` is [1, 5]. Only 4 of the 5
place classes have data in the 2026-12-03 recordings (library, lecture, cafeteria, parking; there
is no `other`). The head keeps 5 outputs to match the contract and the joint-state index used by
the HMM (T10); the `other` logit is effectively dead (its class is never a training target), so it
sits at whatever bias/weights initialisation and random training noise leave it. Downstream code
must treat `other` as "not represented in training" for this model. This is documented here and in
results/place/metrics.json.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ctx.features import PLACE_WIN
from ctx.labels import PLACES

N_CHANNELS = 3
N_CLASSES = len(PLACES)  # 5 (only 4 present in the data; the 5th, `other`, is a dead output)


class InputStandardize(nn.Module):
    """y = (x - mean) / std, per channel. Buffers so they travel with the traced graph."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        mean = np.asarray(mean, dtype=np.float32).reshape(1, N_CHANNELS, 1)
        std = np.clip(np.asarray(std, dtype=np.float32), 1e-6, None).reshape(1, N_CHANNELS, 1)
        self.register_buffer("mean", torch.from_numpy(mean))
        self.register_buffer("std", torch.from_numpy(std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class PlaceCNN(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, n_classes: int = N_CLASSES):
        super().__init__()
        self.standardize = InputStandardize(mean, std)
        self.features = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.standardize(x)))


def example_input() -> torch.Tensor:
    """A [1, 3, 100] example for tracing / Core ML conversion."""
    return torch.zeros(1, N_CHANNELS, PLACE_WIN, dtype=torch.float32)
