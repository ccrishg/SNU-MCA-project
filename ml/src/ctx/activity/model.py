"""1D-CNN for activity recognition (docs/PLAN.md, section 5).

Architecture: three Conv1d blocks (32, 64, 64 channels; kernels 7, 5, 5) each with BatchNorm and
ReLU, global average pooling, and a 5-way linear head. The input standardisation (per-channel mean
and std measured on the training set) is baked in as the first layer, so the model takes the raw
6-channel activity features and the exported Core ML graph is self-contained (the Swift side only
has to compute features, not normalise).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ctx.features import ACTIVITY_WIN
from ctx.labels import ACTIVITIES

N_CHANNELS = 6
N_CLASSES = len(ACTIVITIES)  # 5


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


class ActivityCNN(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, n_classes: int = N_CLASSES):
        super().__init__()
        self.standardize = InputStandardize(mean, std)
        self.features = nn.Sequential(
            nn.Conv1d(N_CHANNELS, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(self.standardize(x)))


def example_input() -> torch.Tensor:
    """A [1, 6, 250] example for tracing / Core ML conversion."""
    return torch.zeros(1, N_CHANNELS, ACTIVITY_WIN, dtype=torch.float32)
