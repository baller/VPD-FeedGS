from __future__ import annotations

import torch
from torch import nn

from .bounded_residual import BoundedLogDepthResidual


def depth_to_pointcloud(depth: torch.Tensor, intr: torch.Tensor, extr: torch.Tensor) -> torch.Tensor:
    """Convert z-depth maps to flattened world-space points."""
    bsz, _, height, width = depth.shape
    fx = intr[:, 0, 0].view(bsz, 1, 1)
    fy = intr[:, 1, 1].view(bsz, 1, 1)
    cx = intr[:, 0, 2].view(bsz, 1, 1)
    cy = intr[:, 1, 2].view(bsz, 1, 1)

    v_c = torch.arange(height, device=depth.device, dtype=depth.dtype).view(1, height, 1)
    u_c = torch.arange(width, device=depth.device, dtype=depth.dtype).view(1, 1, width)
    u_c = u_c.expand(bsz, height, width)
    v_c = v_c.expand(bsz, height, width)

    z = depth[:, 0]
    x_cam = (u_c - cx) * z / fx
    y_cam = (v_c - cy) * z / fy
    pts_cam = torch.stack([x_cam, y_cam, z], dim=-1)

    rot = extr[:, :3, :3]
    trans = extr[:, :3, 3]
    pts_flat = pts_cam.reshape(bsz, height * width, 3)
    return (pts_flat - trans.unsqueeze(1)) @ rot


class BGLGaussianLifting(nn.Module):
    """Wrap the current GS regressor and expose explicit parent Gaussian packs."""

    def __init__(
        self,
        gs_regresser: nn.Module,
        use_bgl: bool = False,
        delta_max: float = 0.10,
        direct_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "gs_regresser", gs_regresser)
        self.residual = BoundedLogDepthResidual(delta_max=delta_max) if use_bgl else None
        self.direct_eps = float(direct_eps)

    @property
    def mode(self) -> str:
        if self.residual is None:
            return "pseudo_depth"
        if self.residual.delta_max <= 0:
            return "scheduled_off"
        return "bounded_log"

    @property
    def delta_max(self) -> float | None:
        return self.residual.delta_max if self.residual is not None else None

    def set_delta_max(self, delta_max: float) -> None:
        if self.residual is None:
            return
        self.residual.delta_max = float(max(delta_max, 0.0))

    def forward(
        self,
        img_lr: torch.Tensor,
        d_pseudo_l: torch.Tensor,
        d_pseudo_r: torch.Tensor,
        img_feat,
        intr_l: torch.Tensor,
        intr_r: torch.Tensor,
        extr_l: torch.Tensor,
        extr_r: torch.Tensor,
        prior_feat=None,
    ) -> dict:
        del prior_feat
        bsz = d_pseudo_l.shape[0]
        d_pseudo_lr = torch.cat([d_pseudo_l, d_pseudo_r], dim=0)
        rot_maps, scale_maps, opacity_maps, raw_delta_lr = self.gs_regresser(
            img_lr, d_pseudo_lr, img_feat
        )

        rot_l, rot_r = torch.split(rot_maps, [bsz, bsz], dim=0)
        scale_l, scale_r = torch.split(scale_maps, [bsz, bsz], dim=0)
        opacity_l, opacity_r = torch.split(opacity_maps, [bsz, bsz], dim=0)
        raw_l, raw_r = torch.split(raw_delta_lr, [bsz, bsz], dim=0)

        left_depth = self._apply_residual(d_pseudo_l, raw_l)
        right_depth = self._apply_residual(d_pseudo_r, raw_r)
        left_depth["xyz"] = depth_to_pointcloud(left_depth["d_final"], intr_l, extr_l)
        right_depth["xyz"] = depth_to_pointcloud(right_depth["d_final"], intr_r, extr_r)

        left = {
            **left_depth,
            "rot_maps": rot_l,
            "scale_maps": scale_l,
            "opacity_maps": opacity_l,
        }
        right = {
            **right_depth,
            "rot_maps": rot_r,
            "scale_maps": scale_r,
            "opacity_maps": opacity_r,
        }
        return {
            "mode": self.mode,
            "delta_max": self.residual.delta_max if self.residual is not None else None,
            "left": left,
            "right": right,
            "lr": {
                "rot_maps": rot_maps,
                "scale_maps": scale_maps,
                "opacity_maps": opacity_maps,
                "raw_delta": raw_delta_lr,
            },
        }

    def _apply_residual(self, d_pseudo: torch.Tensor, raw_delta: torch.Tensor) -> dict:
        if self.residual is not None:
            if self.residual.delta_max <= 0:
                return {
                    "d_final": d_pseudo,
                    "delta": torch.zeros_like(raw_delta),
                    "ratio": torch.ones_like(d_pseudo),
                    "raw_delta": raw_delta,
                }
            return self.residual(d_pseudo, raw_delta)
        return {
            "d_final": d_pseudo,
            "raw_delta": raw_delta,
        }
