from __future__ import annotations

import torch
from torch import nn


class BoundedLogDepthResidual(nn.Module):
    """Apply a bounded multiplicative depth residual around pseudo depth."""

    def __init__(self, delta_max: float = 0.10) -> None:
        super().__init__()
        if delta_max <= 0:
            raise ValueError("delta_max must be positive")
        self.delta_max = float(delta_max)

    def forward(self, d_pseudo: torch.Tensor, raw_delta: torch.Tensor) -> dict[str, torch.Tensor]:
        if torch.any(d_pseudo <= 0):
            raise ValueError("d_pseudo must be positive for bounded log-depth residual")
        delta = self.delta_max * torch.tanh(raw_delta)
        ratio = torch.exp(delta)
        d_final = d_pseudo * ratio
        return {
            "d_final": d_final,
            "delta": delta,
            "ratio": ratio,
            "raw_delta": raw_delta,
        }
