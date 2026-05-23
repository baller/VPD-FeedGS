from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pag_splat_0307.model import depth_to_pointcloud, resolve_da3_checkpoint
from pag_splat_0307.prior_extractor import MonoPriorExtractor


class DirectGaussianHead(nn.Module):
    """Minimal full-resolution Gaussian head from DA3 feature + RGB."""

    def __init__(
        self,
        feat_channels: int = 256,
        hidden_dim: int = 64,
        scale_max: float = 0.002,
    ) -> None:
        super().__init__()
        self.scale_max = float(scale_max)
        self.shared = nn.Sequential(
            nn.Conv2d(feat_channels + 3, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
        )
        self.rot_head = nn.Conv2d(hidden_dim, 4, 1)
        self.scale_head = nn.Conv2d(hidden_dim, 3, 1)
        self.opacity_head = nn.Conv2d(hidden_dim, 1, 1)

    def forward(self, feat: torch.Tensor, image: torch.Tensor) -> dict[str, torch.Tensor]:
        feat_full = F.interpolate(
            feat, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        image_01 = image * 0.5 + 0.5
        shared = self.shared(torch.cat([feat_full, image_01], dim=1))
        return {
            "rot": F.normalize(self.rot_head(shared), p=2, dim=1, eps=1e-6),
            "scale": F.softplus(self.scale_head(shared)).clamp(max=self.scale_max),
            "opacity": torch.sigmoid(self.opacity_head(shared)),
            "color_map": image_01,
        }


class DA3DirectModel(nn.Module):
    """
    Direct DA3 baseline:
    image -> frozen DA3 depth/features -> direct point cloud -> Gaussian head.
    """

    def __init__(
        self,
        da3_net: nn.Module,
        embed_dim: int,
        feat_channels: int = 256,
        feat_stride: int = 4,
        feat_layer: int = 8,
        head_dim: int = 64,
        scale_max: float = 0.002,
    ) -> None:
        super().__init__()
        self.prior_extractor = MonoPriorExtractor(
            da3_net=da3_net,
            embed_dim=embed_dim,
            feat_channels=feat_channels,
            feat_stride=feat_stride,
            feat_layer=feat_layer,
        )
        self.gaussian_head = DirectGaussianHead(
            feat_channels=feat_channels,
            hidden_dim=head_dim,
            scale_max=scale_max,
        )

    def count_parameters(self) -> dict[str, int]:
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            "da3_frozen": sum(p.numel() for p in self.prior_extractor.da3_net.parameters()),
            "da3_feature_proj": count(self.prior_extractor.feat_proj)
            + count(self.prior_extractor.feat_refine),
            "gaussian_head": count(self.gaussian_head),
            "total_trainable": count(self),
        }

    @staticmethod
    def _flatten_map(t: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = t.shape
        return t.permute(0, 2, 3, 1).reshape(batch, height * width, channels)

    def _apply_view(
        self,
        data_view: dict,
        feat: torch.Tensor,
        depth: torch.Tensor,
    ) -> dict:
        img = data_view["img"]
        depth = depth.clamp_min(1e-6)
        gs = self.gaussian_head(feat, img)
        data_view["depth"] = depth
        data_view["depth_init"] = depth.detach().clone()
        data_view["xyz"] = depth_to_pointcloud(depth, data_view["intr"], data_view["extr"])
        data_view["rot"] = self._flatten_map(gs["rot"])
        data_view["scale"] = self._flatten_map(gs["scale"])
        data_view["opacity"] = self._flatten_map(gs["opacity"])
        data_view["color_map"] = gs["color_map"]
        data_view["rot_map"] = gs["rot"]
        data_view["scale_map"] = gs["scale"]
        data_view["opacity_map"] = gs["opacity"]
        return data_view

    def forward(self, data: dict, is_train: bool = True, global_step: int | None = None) -> dict:
        lm = data["lmain"]
        rm = data["rmain"]
        feat_l, feat_r, depth_l, depth_r = self.prior_extractor(lm["img"], rm["img"])
        self._apply_view(lm, feat_l, depth_l)
        self._apply_view(rm, feat_r, depth_r)
        data["da3_direct_depth_l"] = depth_l
        data["da3_direct_depth_r"] = depth_r
        return data


def _infer_embed_dim(da3_api) -> int:
    try:
        for name, param in da3_api.model.backbone.named_parameters():
            if "patch_embed" in name and "weight" in name and param.ndim == 4:
                return int(param.shape[0])
    except Exception:
        pass
    return 768


def build_da3_direct(
    da3_checkpoint: str | None = None,
    da3_model_name: str = "da3-large",
    feat_channels: int = 256,
    feat_stride: int = 4,
    feat_layer: int = 8,
    head_dim: int = 64,
    scale_max: float = 0.002,
    device: str = "cuda",
) -> DA3DirectModel:
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "未找到 depth_anything_3 包，请将 /data/sifang/Depth-Anything-3/src 加入 PYTHONPATH。"
        ) from exc

    da3_checkpoint = resolve_da3_checkpoint(da3_checkpoint)
    if da3_checkpoint is not None:
        da3_api = DepthAnything3.from_pretrained(da3_checkpoint)
    else:
        da3_api = DepthAnything3(model_name=da3_model_name)
    da3_api = da3_api.to(device).eval()
    embed_dim = _infer_embed_dim(da3_api)
    print(f"[DA3Direct] embed_dim={embed_dim}")
    return DA3DirectModel(
        da3_net=da3_api.model,
        embed_dim=embed_dim,
        feat_channels=feat_channels,
        feat_stride=feat_stride,
        feat_layer=feat_layer,
        head_dim=head_dim,
        scale_max=scale_max,
    ).to(device)
