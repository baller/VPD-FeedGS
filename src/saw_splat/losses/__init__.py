from __future__ import annotations

from typing import Any

import torch

from .photometric import photometric_loss
from .regularization import (
    anchor_chamfer_distance_loss,
    bounded_delta_regularization,
    chamfer_distance_loss,
)
from .reprojection import reprojection_depth_consistency, reprojection_residual_map
from .sparse_anchor import sparse_anchor_depth_loss

__all__ = [
    "bounded_delta_regularization",
    "anchor_chamfer_distance_loss",
    "chamfer_distance_loss",
    "photometric_loss",
    "reprojection_depth_consistency",
    "reprojection_residual_map",
    "sparse_anchor_depth_loss",
    "compute_total_loss",
]


def _metric_value(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach())
    if isinstance(value, (int, float)):
        return float(value)
    return 0.0


def compute_total_loss(
    render: torch.Tensor,
    target: torch.Tensor,
    *,
    scale_regular: torch.Tensor | float | int | None = None,
    opacity_regular: torch.Tensor | float | int | None = None,
    delta: torch.Tensor | None = None,
    anchor_depth: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    reprojection_depth:
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    | None = None,
    chamfer: torch.Tensor | float | int | None = None,
    rgb_l1: float = 0.8,
    rgb_ssim: float = 0.2,
    delta_weight: float = 0.01,
    anchor_weight: float = 0.05,
    reprojection_weight: float = 0.02,
    scale_weight: float = 0.001,
    opacity_weight: float = 0.001,
    chamfer_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    total, metrics = photometric_loss(render, target, l1_weight=rgb_l1, ssim_weight=rgb_ssim)

    l_delta = total.new_tensor(0.0)
    if delta is not None:
        l_delta = bounded_delta_regularization(delta)
        total = total + float(delta_weight) * l_delta

    l_anchor = total.new_tensor(0.0)
    if anchor_depth is not None:
        d_final, uv_anchor, z_anchor = anchor_depth
        l_anchor, anchor_metrics = sparse_anchor_depth_loss(d_final, uv_anchor, z_anchor)
        total = total + float(anchor_weight) * l_anchor
        metrics.update(anchor_metrics)

    l_reproj = total.new_tensor(0.0)
    if reprojection_depth is not None:
        d_i, d_j, intr_i, extr_i, intr_j, extr_j = reprojection_depth
        l_reproj, reproj_metrics = reprojection_depth_consistency(d_i, d_j, intr_i, extr_i, intr_j, extr_j)
        total = total + float(reprojection_weight) * l_reproj
        metrics.update(reproj_metrics)

    l_scale = total.new_tensor(0.0)
    if scale_regular is not None:
        l_scale = scale_regular if isinstance(scale_regular, torch.Tensor) else total.new_tensor(float(scale_regular))
        total = total + float(scale_weight) * l_scale

    l_opacity = total.new_tensor(0.0)
    if opacity_regular is not None:
        l_opacity = opacity_regular if isinstance(opacity_regular, torch.Tensor) else total.new_tensor(float(opacity_regular))
        total = total + float(opacity_weight) * l_opacity

    l_chamfer = total.new_tensor(0.0)
    if chamfer is not None:
        l_chamfer = chamfer if isinstance(chamfer, torch.Tensor) else total.new_tensor(float(chamfer))
        total = total + float(chamfer_weight) * l_chamfer

    metrics.update(
        {
            "loss/rgb": _metric_value(metrics.get("loss/rgb", total)),
            "loss/l1": _metric_value(metrics.get("loss/l1", total)),
            "loss/ssim": _metric_value(metrics.get("loss/ssim", total)),
            "loss/delta_reg": float(l_delta.detach()),
            "loss/anchor_depth": _metric_value(metrics.get("loss/anchor_depth", 0.0)),
            "loss/reprojection_depth": _metric_value(metrics.get("loss/reprojection_depth", 0.0)),
            "loss/scale": float(l_scale.detach()),
            "loss/opacity": float(l_opacity.detach()),
            "loss/chamfer": float(l_chamfer.detach()),
        }
    )
    return total, metrics
