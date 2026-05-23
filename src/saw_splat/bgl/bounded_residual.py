from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class BGLDeltaSchedule:
    """Linear delta_max schedule with an initial disabled interval."""

    enable_step: int = 5000
    end_step: int = 15000
    start_delta: float = 0.30
    end_delta: float = 0.10

    def value_at(self, step: int | None) -> float:
        step_i = 0 if step is None else max(int(step), 0)
        enable = max(int(self.enable_step), 0)
        end = max(int(self.end_step), enable)
        if step_i < enable:
            return 0.0
        if end == enable or step_i >= end:
            return float(self.end_delta)
        progress = (step_i - enable) / float(end - enable)
        return float(self.start_delta) + progress * (float(self.end_delta) - float(self.start_delta))

    @classmethod
    def from_config(cls, config: object | None) -> "BGLDeltaSchedule | None":
        if not config:
            return None
        getter = config.get if isinstance(config, dict) else lambda key, default=None: getattr(config, key, default)
        return cls(
            enable_step=int(getter("enable_step", 5000)),
            end_step=int(getter("end_step", 15000)),
            start_delta=float(getter("start_delta", 0.30)),
            end_delta=float(getter("end_delta", 0.10)),
        )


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
