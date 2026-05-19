from __future__ import annotations

import torch

from vpd_feedgs.loss_utils import l1_loss, ssim


def photometric_loss(
    render: torch.Tensor,
    target: torch.Tensor,
    l1_weight: float = 0.8,
    ssim_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    ll1 = l1_loss(render, target)
    lssim = 1.0 - ssim(render, target)
    loss = float(l1_weight) * ll1 + float(ssim_weight) * lssim
    return loss, {
        "loss/rgb": float(loss.detach()),
        "loss/l1": float(ll1.detach()),
        "loss/ssim": float(lssim.detach()),
    }
