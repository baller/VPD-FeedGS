from __future__ import annotations

import math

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
        depth_grad: torch.Tensor,
    ) -> torch.Tensor:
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


def split_budget_loss(p_split: torch.Tensor, split_ratio: float) -> torch.Tensor:
    return torch.abs(p_split.mean() - float(split_ratio))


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
