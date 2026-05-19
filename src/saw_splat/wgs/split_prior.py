from __future__ import annotations

import torch

from .wavelet import normalize_per_image, wavelet_energy


def dual_domain_split_prior(
    prior_feat: torch.Tensor,
    d_pseudo: torch.Tensor,
    feature_weight: float = 0.5,
    depth_weight: float = 0.5,
) -> torch.Tensor:
    if d_pseudo.dim() == 3:
        d_pseudo = d_pseudo.unsqueeze(1)
    if d_pseudo.dim() != 4:
        raise ValueError(f"expected depth [B,1,H,W] or [B,H,W], got {tuple(d_pseudo.shape)}")

    e_f = normalize_per_image(wavelet_energy(prior_feat, d_pseudo.shape[-2:]))
    e_d = normalize_per_image(wavelet_energy(torch.log(d_pseudo.clamp_min(1e-4)), d_pseudo.shape[-2:]))
    return normalize_per_image(feature_weight * e_f + depth_weight * e_d)
