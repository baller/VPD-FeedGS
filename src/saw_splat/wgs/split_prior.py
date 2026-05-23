from __future__ import annotations

import torch
import torch.nn.functional as F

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
    feature_energy = normalize_per_image(wavelet_energy(prior_feat, size))

    if rgb is None:
        rgb_energy = torch.zeros_like(feature_energy)
    else:
        if rgb.dim() != 4:
            raise ValueError(f"expected rgb [B,3,H,W], got {tuple(rgb.shape)}")
        rgb_energy = normalize_per_image(wavelet_energy(rgb, size))

    depth_log = torch.log(d_pseudo.clamp_min(1e-4))
    depth_energy = normalize_per_image(wavelet_energy(depth_log, size))
    depth_grad = torch.zeros_like(depth_energy)
    depth_grad[:, :, 1:, :] += torch.abs(depth_log[:, :, 1:, :] - depth_log[:, :, :-1, :])
    depth_grad[:, :, :, 1:] += torch.abs(depth_log[:, :, :, 1:] - depth_log[:, :, :, :-1])
    depth_grad = normalize_per_image(depth_energy + depth_grad)

    if reproj_residual is None:
        reproj_energy = torch.zeros_like(depth_energy)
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
