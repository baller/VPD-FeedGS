from __future__ import annotations

import torch

from saw_splat.sapd.affine_calibration import sample_depth_at_uv


def sparse_anchor_depth_loss(
    d_final: torch.Tensor,
    uv_anchor: torch.Tensor,
    z_anchor: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    z_anchor = z_anchor.to(device=d_final.device, dtype=d_final.dtype).view(-1)
    uv_anchor = uv_anchor.to(device=d_final.device, dtype=d_final.dtype)
    valid = torch.isfinite(uv_anchor).all(dim=1) & torch.isfinite(z_anchor) & (z_anchor > eps)
    if not bool(valid.any()):
        loss = d_final.new_tensor(0.0)
        return loss, {"loss/anchor_depth": 0.0, "anchor/count": 0}

    sampled = sample_depth_at_uv(d_final, uv_anchor[valid]).clamp_min(eps)
    target = z_anchor[valid].clamp_min(eps)
    loss = torch.abs(torch.log(sampled) - torch.log(target)).mean()
    return loss, {
        "loss/anchor_depth": float(loss.detach()),
        "anchor/count": int(valid.sum().item()),
    }
