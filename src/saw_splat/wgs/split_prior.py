from __future__ import annotations

import torch
import torch.nn.functional as F

from .wavelet import normalize_per_image, wavelet_energy


def _feature_wavelet_energy(prior_feat: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
    energy = wavelet_energy(prior_feat, output_size)
    source_range = prior_feat.flatten(2).amax(dim=-1) - prior_feat.flatten(2).amin(dim=-1)
    active = (source_range > 1e-8).any(dim=1).view(prior_feat.shape[0], 1, 1, 1)
    return torch.where(active, energy, torch.zeros_like(energy))


def dual_domain_split_prior(
    prior_feat: torch.Tensor,
    d_pseudo: torch.Tensor,
    feature_weight: float = 0.5,
    depth_weight: float = 0.5,
) -> torch.Tensor:
    del depth_weight
    if d_pseudo.dim() == 3:
        d_pseudo = d_pseudo.unsqueeze(1)
    if d_pseudo.dim() != 4:
        raise ValueError(f"expected depth [B,1,H,W] or [B,H,W], got {tuple(d_pseudo.shape)}")

    e_f = _feature_wavelet_energy(prior_feat, d_pseudo.shape[-2:])
    return normalize_per_image(feature_weight * e_f)


def fused_split_prior(
    prior_feat: torch.Tensor,
    d_pseudo: torch.Tensor,
    rgb: torch.Tensor | None = None,
    reproj_residual: torch.Tensor | None = None,
    feature_weight: float = 0.5,
    rgb_weight: float = 0.0,
    depth_weight: float = 0.3,
    reprojection_weight: float = 0.2,
    return_components: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if d_pseudo.dim() == 3:
        d_pseudo = d_pseudo.unsqueeze(1)
    if d_pseudo.dim() != 4:
        raise ValueError(f"expected depth [B,1,H,W] or [B,H,W], got {tuple(d_pseudo.shape)}")

    size = d_pseudo.shape[-2:]
    feature_energy = _feature_wavelet_energy(prior_feat, size)

    if rgb is None:
        rgb_energy = torch.zeros_like(feature_energy)
    else:
        if rgb.dim() != 4:
            raise ValueError(f"expected rgb [B,3,H,W], got {tuple(rgb.shape)}")
        rgb_energy = normalize_per_image(wavelet_energy(rgb, size))

    depth_grad = torch.zeros_like(feature_energy)

    if reproj_residual is None:
        reproj_energy = torch.zeros_like(feature_energy)
    else:
        if reproj_residual.dim() == 3:
            reproj_residual = reproj_residual.unsqueeze(1)
        if reproj_residual.dim() != 4:
            raise ValueError(
                f"expected reprojection residual [B,1,H,W] or [B,H,W], got {tuple(reproj_residual.shape)}"
            )
        reproj_energy = torch.abs(reproj_residual)
        if reproj_energy.shape[1] != 1:
            reproj_energy = reproj_energy.mean(dim=1, keepdim=True)
        reproj_energy = normalize_per_image(reproj_energy)
        if reproj_energy.shape[-2:] != size:
            reproj_energy = F.interpolate(reproj_energy, size=size, mode="bilinear", align_corners=False)
        reproj_energy = normalize_per_image(reproj_energy)

    fused = normalize_per_image(
        feature_weight * feature_energy
        + rgb_weight * rgb_energy
        + depth_weight * depth_grad
        + reprojection_weight * reproj_energy
    )

    if return_components:
        return fused, {
            "feature": feature_energy,
            "rgb": rgb_energy,
            "depth_gradient": depth_grad,
            "reprojection": reproj_energy,
        }
    return fused
