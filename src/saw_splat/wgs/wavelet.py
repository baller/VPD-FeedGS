from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class HaarDWT(nn.Module):
    def forward(self, x: torch.Tensor):
        if x.dim() != 4:
            raise ValueError(f"expected [B, C, H, W], got {tuple(x.shape)}")
        if x.shape[-1] % 2 != 0 or x.shape[-2] % 2 != 0:
            raise ValueError("HaarDWT requires even spatial dimensions")

        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        lh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] + x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hl = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] - x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) * 0.25
        hh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] - x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) * 0.25
        return ll, lh, hl, hh


def normalize_per_image(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.dim() != 4:
        raise ValueError(f"expected [B, C, H, W], got {tuple(x.shape)}")
    flat = x.flatten(2)
    min_v = flat.min(dim=-1, keepdim=True).values.view(x.shape[0], x.shape[1], 1, 1)
    max_v = flat.max(dim=-1, keepdim=True).values.view(x.shape[0], x.shape[1], 1, 1)
    return (x - min_v) / (max_v - min_v + eps)


def wavelet_energy(x: torch.Tensor, output_size: tuple[int, int] | None = None) -> torch.Tensor:
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if x.dim() != 4:
        raise ValueError(f"expected [B, C, H, W] or [B, H, W], got {tuple(x.shape)}")

    def _phase_energy(x_phase: torch.Tensor) -> torch.Tensor:
        _, lh, hl, hh = HaarDWT()(x_phase)
        return torch.sqrt(lh.pow(2) + hl.pow(2) + hh.pow(2) + 1e-8).mean(dim=1, keepdim=True)

    padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
    phases = [
        padded[:, :, 0 : x.shape[-2], 0 : x.shape[-1]],
        padded[:, :, 0 : x.shape[-2], 1 : x.shape[-1] + 1],
        padded[:, :, 1 : x.shape[-2] + 1, 0 : x.shape[-1]],
        padded[:, :, 1 : x.shape[-2] + 1, 1 : x.shape[-1] + 1],
    ]
    energy = torch.stack([_phase_energy(phase) for phase in phases], dim=0).max(dim=0).values
    if output_size is not None:
        energy = F.interpolate(energy, size=output_size, mode="bilinear", align_corners=False)
    return normalize_per_image(energy)
