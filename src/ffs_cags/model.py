from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffs_feature_extractor import FFSFeatureExtractor, FFSFeatures
from .heads import ConfidenceExtractor, FeatureAdapter, GaussianHead


def depth_to_pointcloud(depth: torch.Tensor, intr: torch.Tensor, extr: torch.Tensor) -> torch.Tensor:
    """Convert metric z-depth [B,1,H,W] to flattened world points [B,H*W,3]."""
    batch, _, height, width = depth.shape
    fx = intr[:, 0, 0].view(batch, 1, 1)
    fy = intr[:, 1, 1].view(batch, 1, 1)
    cx = intr[:, 0, 2].view(batch, 1, 1)
    cy = intr[:, 1, 2].view(batch, 1, 1)

    v = torch.arange(height, device=depth.device, dtype=torch.float32).view(1, height, 1)
    u = torch.arange(width, device=depth.device, dtype=torch.float32).view(1, 1, width)
    u = u.expand(batch, height, width)
    v = v.expand(batch, height, width)

    z = depth[:, 0]
    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    pts_cam = torch.stack([x_cam, y_cam, z], dim=-1)

    rot = extr[:, :3, :3]
    trans = extr[:, :3, 3]
    pts_flat = pts_cam.reshape(batch, height * width, 3)
    return (pts_flat - trans.unsqueeze(1)) @ rot


class FFSCAGSModel(nn.Module):
    """Minimal frozen-FFS geometry + learned Gaussian/CAGS attributes model."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        ffs_cags_cfg = cfg.ffs_cags
        self.ffs_extractor = FFSFeatureExtractor(cfg)
        self.adapter = FeatureAdapter(
            self.ffs_extractor.feat_dims,
            out_channels=int(ffs_cags_cfg.adapt_channels),
            use_context=bool(ffs_cags_cfg.use_context),
            use_gru=bool(ffs_cags_cfg.use_gru),
            context_net_dim=self.ffs_extractor.context_net_dim,
            context_inp_dim=self.ffs_extractor.context_inp_dim,
        )
        self.confidence = ConfidenceExtractor(mode=str(ffs_cags_cfg.confidence_mode))
        self.gaussian_head = GaussianHead(
            in_channels=int(ffs_cags_cfg.adapt_channels) + 3 + 1,
            hidden_dim=int(ffs_cags_cfg.head_dim),
            split_hidden_dim=int(ffs_cags_cfg.split_hidden),
            confidence_alpha=float(ffs_cags_cfg.confidence_alpha),
            confidence_beta=float(ffs_cags_cfg.confidence_beta),
            max_scale=float(ffs_cags_cfg.max_scale),
            k_max=int(ffs_cags_cfg.k_max),
            max_pos_offset=float(ffs_cags_cfg.max_pos_offset),
        )

    def freeze_bn(self) -> None:
        self.ffs_extractor.freeze_bn()

    def count_parameters(self) -> dict[str, int]:
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            "ffs_extractor_frozen": sum(p.numel() for p in self.ffs_extractor.parameters()),
            "adapter": count(self.adapter),
            "confidence": count(self.confidence),
            "gaussian_head": count(self.gaussian_head),
            "total_trainable": count(self),
        }

    def _process_view(
        self,
        view_data: dict,
        ffs_feat: FFSFeatures,
        tf_x_abs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        adapted = self.adapter(
            ffs_feat.backbone_feats_left,
            context_net=ffs_feat.context_net,
            context_inp=ffs_feat.context_inp,
            gru_hidden=ffs_feat.gru_hidden,
        )
        confidence_1_4 = self.confidence(ffs_feat.cost_prob)
        height, width = view_data["img"].shape[-2:]
        feat_full = F.interpolate(
            adapted, size=(height, width), mode="bilinear", align_corners=True
        )
        conf_full = F.interpolate(
            confidence_1_4, size=(height, width), mode="bilinear", align_corners=True
        )

        depth = ffs_feat.disparity / tf_x_abs
        xyz = depth_to_pointcloud(depth, view_data["intr"], view_data["extr"])
        valid = view_data["mask"][:, :1] > 0.5
        pts_valid = valid.reshape(valid.shape[0], -1)
        image_01 = view_data["img"] * 0.5 + 0.5

        head_out = self.gaussian_head(
            feat_full=feat_full,
            image_01=image_01,
            confidence_full=conf_full,
            parent_xyz=xyz,
            parent_valid=pts_valid,
        )
        return {
            "depth": depth,
            "xyz": xyz,
            "pts_valid": pts_valid,
            "confidence": confidence_1_4,
            **head_out,
        }

    def forward(self, data: dict, is_train: bool = True, global_step: int | None = None) -> dict:
        ffs = self.ffs_extractor(data, return_both_views=True)
        tf_x_abs = data["lmain"]["Tf_x"].abs()
        while tf_x_abs.dim() < 4:
            tf_x_abs = tf_x_abs.unsqueeze(-1)

        left = self._process_view(data["lmain"], ffs["left"], tf_x_abs)
        right = self._process_view(data["rmain"], ffs["right"], tf_x_abs)

        for view_key, result in (("lmain", left), ("rmain", right)):
            data[view_key]["depth"] = result["depth"]
            data[view_key]["depth_init"] = result["depth"].detach().clone()
            data[view_key]["xyz"] = result["xyz"]
            data[view_key]["pts_valid"] = result["pts_valid"]
            data[view_key]["rot"] = result["rot"]
            data[view_key]["scale"] = result["scale"]
            data[view_key]["opacity"] = result["opacity"]
            data[view_key]["rot_map"] = result["rot_map"]
            data[view_key]["scale_map"] = result["scale_map"]
            data[view_key]["opacity_map"] = result["opacity_map"]
            data[view_key]["sub_xyz"] = result["sub_xyz"]
            data[view_key]["sub_rot"] = result["sub_rot"]
            data[view_key]["sub_scale"] = result["sub_scale"]
            data[view_key]["sub_opacity"] = result["sub_opacity"]
            data[view_key]["sub_rgb"] = result["sub_rgb"]
            data[view_key]["sub_valid"] = result["sub_valid"]

        data["_ffs_cags_extras"] = {
            "confidence_left": left["confidence"],
            "confidence_right": right["confidence"],
            "split_weights_left": left["split_weights"],
            "split_weights_right": right["split_weights"],
        }
        return data


def build_ffs_cags(cfg) -> FFSCAGSModel:
    return FFSCAGSModel(cfg)
