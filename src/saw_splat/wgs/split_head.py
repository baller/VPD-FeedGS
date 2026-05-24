from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


class SplitHead(nn.Module):
    def __init__(self, parent_feat_channels: int, hidden_channels: int = 32):
        super().__init__()
        in_channels = int(parent_feat_channels) + 1 + 1 + 3 + 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(
        self,
        parent_feat: torch.Tensor,
        split_prior: torch.Tensor,
        opacity: torch.Tensor,
        scale: torch.Tensor,
        depth_grad: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if depth_grad is None:
            depth_grad = torch.zeros_like(split_prior)
        tensors = [parent_feat, split_prior, opacity, scale, depth_grad]
        height, width = split_prior.shape[-2:]
        aligned = [
            tensor
            if tensor.shape[-2:] == (height, width)
            else torch.nn.functional.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
            for tensor in tensors
        ]
        logits = self.net(torch.cat(aligned, dim=1))
        return torch.sigmoid(logits)


class SoftWGSModulator(nn.Module):
    """Continuous WGS path: use gamma to modulate parent Gaussian detail."""

    def __init__(
        self,
        gamma_scale_strength: float = 0.25,
        gamma_opacity_strength: float = 0.20,
    ) -> None:
        super().__init__()
        self.gamma_scale_strength = float(gamma_scale_strength)
        self.gamma_opacity_strength = float(gamma_opacity_strength)

    def forward(
        self,
        split_prior: torch.Tensor,
        scale: torch.Tensor,
        opacity: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if split_prior.dim() != 4 or split_prior.shape[1] != 1:
            raise ValueError(f"expected split_prior [B,1,H,W], got {tuple(split_prior.shape)}")
        height, width = scale.shape[-2:]
        gamma = split_prior.clamp(0.0, 1.0)
        if gamma.shape[-2:] != (height, width):
            gamma = torch.nn.functional.interpolate(gamma, size=(height, width), mode="bilinear", align_corners=False)
        gamma = gamma.clamp(0.0, 1.0)

        opacity_gamma = gamma
        if opacity_gamma.shape[-2:] != opacity.shape[-2:]:
            opacity_gamma = torch.nn.functional.interpolate(
                opacity_gamma,
                size=opacity.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        modulated_scale = scale * (1.0 - self.gamma_scale_strength * gamma)
        modulated_opacity = (opacity * (1.0 + self.gamma_opacity_strength * opacity_gamma)).clamp(0.0, 1.0)
        return {
            "gamma": gamma,
            "scale": modulated_scale.clamp_min(1e-8),
            "opacity": modulated_opacity,
        }


def split_budget_loss(p_split: torch.Tensor, split_ratio: float) -> torch.Tensor:
    return torch.abs(p_split.mean() - float(split_ratio))


@dataclass(frozen=True)
class BudgetLossScheduler:
    target_weight: float = 0.01
    warmup_steps: int = 0
    ramp_steps: int = 0

    def weight_at(self, step: int | None) -> float:
        step_i = 0 if step is None else max(int(step), 0)
        if step_i < int(self.warmup_steps):
            return 0.0
        if self.ramp_steps <= 0:
            return float(self.target_weight)
        progress = (step_i - int(self.warmup_steps)) / max(float(self.ramp_steps), 1.0)
        return float(self.target_weight) * max(0.0, min(progress, 1.0))

    def loss(self, loss_value: torch.Tensor, step: int | None) -> torch.Tensor:
        return loss_value * self.weight_at(step)


def topk_split_mask(p_split: torch.Tensor, split_ratio: float, min_children: int = 1) -> torch.Tensor:
    if p_split.dim() != 4 or p_split.shape[1] != 1:
        raise ValueError(f"expected p_split [B,1,H,W], got {tuple(p_split.shape)}")
    batch_size = p_split.shape[0]
    flat = p_split.flatten(1)
    num_parent = flat.shape[1]
    k = max(int(math.ceil(num_parent * float(split_ratio))), int(min_children))
    k = min(k, num_parent)
    _, indices = torch.topk(flat, k=k, dim=1)
    mask = torch.zeros(batch_size, num_parent, dtype=torch.bool, device=p_split.device)
    mask.scatter_(1, indices, True)
    return mask
