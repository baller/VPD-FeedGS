"""
PAGSplat 简化主模型

目标：
  - 保留 DA3 单目先验提取
  - 保留相机感知的尺度对齐
  - 回退到原 GPS+ 风格的 GSRegresser
  - 输出与 lib.GaussianRender.pts2render 兼容的字段
"""

from __future__ import annotations

import os
from typing import Dict

import torch
import torch.nn as nn

from saw_splat.feature_extractor import UnetExtractor
from saw_splat.gs_regressor import GSRegresser
from saw_splat.bgl import BGLGaussianLifting
from saw_splat.render import concat_children, pack_parent_gaussians
from saw_splat.sapd.pipeline import SAPDPipeline
from saw_splat.wgs import (
    ConstrainedChildGenerator,
    SoftWGSModulator,
    SplitHead,
    fused_split_prior,
    split_budget_loss,
    topk_split_mask,
)
from saw_splat.losses.reprojection import reprojection_residual_map

from .prior_extractor import MonoPriorExtractor
from .scale_align import ScaleAlignmentMLP


def depth_to_pointcloud(
    depth: torch.Tensor,
    intr: torch.Tensor,
    extr: torch.Tensor,
) -> torch.Tensor:
    """
    将度量深度图 (z 轴) 转换为世界坐标系 3D 点云。

    Args:
        depth: (B, 1, H, W)  度量深度 (正值，米)
        intr:  (B, 3, 3)     相机内参
        extr:  (B, 3, 4)     相机外参 [R|t] (world→camera)

    Returns:
        pts_world: (B, H*W, 3)
    """
    bsz, _, height, width = depth.shape

    fx = intr[:, 0, 0].view(bsz, 1, 1)
    fy = intr[:, 1, 1].view(bsz, 1, 1)
    cx = intr[:, 0, 2].view(bsz, 1, 1)
    cy = intr[:, 1, 2].view(bsz, 1, 1)

    v_c = torch.arange(height, device=depth.device, dtype=torch.float32).view(1, height, 1)
    u_c = torch.arange(width, device=depth.device, dtype=torch.float32).view(1, 1, width)
    u_c = u_c.expand(bsz, height, width)
    v_c = v_c.expand(bsz, height, width)

    z = depth[:, 0]
    x_cam = (u_c - cx) * z / fx
    y_cam = (v_c - cy) * z / fy
    pts_cam = torch.stack([x_cam, y_cam, z], dim=-1)

    rot = extr[:, :3, :3]
    trans = extr[:, :3, 3]
    pts_flat = pts_cam.reshape(bsz, height * width, 3)
    pts_world = (pts_flat - trans.unsqueeze(1)) @ rot
    return pts_world


class PAGSplat(nn.Module):
    """
    简化版 PAG-Splat：
      DA3 prior -> scale align -> GPS+ GSRegresser -> RGB Gaussian render
    """

    def __init__(
        self,
        da3_net: nn.Module,
        embed_dim: int = 768,
        feat_channels: int = 256,
        feat_stride: int = 4,
        feat_layer: int = 8,
        mlp_hidden: int = 256,
        rgb_encoder_dims: list[int] | None = None,
        gs_encoder_dims: list[int] | None = None,
        gs_decoder_dims: list[int] | None = None,
        head_dim: int = 32,
        t12_mode: str = "log_len",
        sapd_pipeline: SAPDPipeline | None = None,
        use_bgl: bool = False,
        bgl_delta_max: float = 0.10,
        use_wgs: bool = False,
        wgs_version: str = "deterministic",
        wgs_split_ratio: float = 0.15,
        wgs_feature_weight: float = 0.5,
        wgs_depth_weight: float = 0.5,
        wgs_rgb_weight: float = 0.0,
        wgs_reprojection_weight: float = 0.0,
        wgs_gamma_scale_strength: float = 0.25,
        wgs_gamma_opacity_strength: float = 0.20,
    ) -> None:
        super().__init__()

        rgb_encoder_dims = rgb_encoder_dims or [32, 48, 96]
        gs_encoder_dims = gs_encoder_dims or [32, 48, 96]
        gs_decoder_dims = gs_decoder_dims or [48, 64, 96]

        self.prior_extractor = MonoPriorExtractor(
            da3_net=da3_net,
            embed_dim=embed_dim,
            feat_channels=feat_channels,
            feat_stride=feat_stride,
            feat_layer=feat_layer,
        )
        self.scale_align = ScaleAlignmentMLP(
            hidden_dim=mlp_hidden,
            t12_mode=t12_mode,
            use_img_feat=True,
            feat_channels=feat_channels,
        )
        self.img_encoder = UnetExtractor(
            in_channel=3,
            encoder_dim=list(rgb_encoder_dims),
        )
        self.gs_parm_regresser = GSRegresser(
            rgb_encoder_dims=rgb_encoder_dims,
            depth_encoder_dims=gs_encoder_dims,
            decoder_dims=gs_decoder_dims,
            head_dim=head_dim,
            rgb_dim=3,
            depth_dim=1,
        )
        self.sapd_pipeline = sapd_pipeline
        self.bgl_lifting = BGLGaussianLifting(
            self.gs_parm_regresser,
            use_bgl=use_bgl,
            delta_max=bgl_delta_max,
        )
        self.use_wgs = bool(use_wgs)
        self.wgs_runtime_enabled = bool(use_wgs)
        self.wgs_version = str(wgs_version)
        self.wgs_split_ratio = float(wgs_split_ratio)
        self.wgs_feature_weight = float(wgs_feature_weight)
        self.wgs_depth_weight = float(wgs_depth_weight)
        self.wgs_rgb_weight = float(wgs_rgb_weight)
        self.wgs_reprojection_weight = float(wgs_reprojection_weight)
        self.wgs_split_head = SplitHead(parent_feat_channels=feat_channels)
        self.wgs_child_generator = ConstrainedChildGenerator()
        self.wgs_soft_modulator = SoftWGSModulator(
            gamma_scale_strength=wgs_gamma_scale_strength,
            gamma_opacity_strength=wgs_gamma_opacity_strength,
        )

    def set_wgs_runtime_enabled(self, enabled: bool) -> None:
        self.wgs_runtime_enabled = bool(enabled)

    def _run_scale_align(
        self,
        img_self: torch.Tensor,
        img_other: torch.Tensor,
        intr_self: torch.Tensor,
        intr_other: torch.Tensor,
        extr_self: torch.Tensor,
        extr_other: torch.Tensor,
        f_mono_self: torch.Tensor,
        f_mono_other: torch.Tensor,
        d_rel_self: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """单视图尺度对齐。"""
        _, _, height, width = img_self.shape
        d_metric, log_s, _ = self.scale_align(
            intr_self,
            intr_other,
            extr_self,
            extr_other,
            d_rel_self,
            height,
            width,
            f_self=f_mono_self,
            f_other=f_mono_other,
        )
        return d_metric, log_s

    def forward(
        self,
        data: Dict,
        is_train: bool = True,
    ) -> Dict:
        del is_train

        lm = data["lmain"]
        rm = data["rmain"]

        img1 = lm["img"]
        img2 = rm["img"]
        intr1 = lm["intr"]
        intr2 = rm["intr"]
        extr1 = lm["extr"]
        extr2 = rm["extr"]

        bsz, _, height, width = img1.shape

        f_mono1, f_mono2, d_rel1, d_rel2 = self.prior_extractor(img1, img2)

        def run_baseline_scale_align():
            d_m1, log_1 = self._run_scale_align(
                img1, img2, intr1, intr2, extr1, extr2, f_mono1, f_mono2, d_rel1
            )
            d_m2, log_2 = self._run_scale_align(
                img2, img1, intr2, intr1, extr2, extr1, f_mono2, f_mono1, d_rel2
            )
            return d_m1, d_m2, log_1, log_2

        if self.sapd_pipeline is not None:
            sapd = self.sapd_pipeline(data, d_rel1, d_rel2)
            d_metric1 = sapd["d_pseudo_l"]
            d_metric2 = sapd["d_pseudo_r"]
            log_s1 = torch.zeros(bsz, device=img1.device, dtype=img1.dtype)
            log_s2 = torch.zeros(bsz, device=img1.device, dtype=img1.dtype)
            data["sapd"] = sapd
        else:
            d_metric1, d_metric2, log_s1, log_s2 = run_baseline_scale_align()

        lr_img = torch.cat([img1, img2], dim=0)
        lr_img_feat = self.img_encoder(lr_img)

        parent = self.bgl_lifting(
            img_lr=lr_img,
            d_pseudo_l=d_metric1,
            d_pseudo_r=d_metric2,
            img_feat=lr_img_feat,
            intr_l=intr1,
            intr_r=intr2,
            extr_l=extr1,
            extr_r=extr2,
        )
        left_parent = parent["left"]
        right_parent = parent["right"]
        d_final1 = left_parent["d_final"]
        d_final2 = right_parent["d_final"]

        if "delta" in left_parent:
            data["bgl"] = {
                "mode": parent["mode"],
                "delta_max": parent["delta_max"],
                "raw_delta_l": left_parent["raw_delta"],
                "raw_delta_r": right_parent["raw_delta"],
                "delta_l": left_parent["delta"],
                "delta_r": right_parent["delta"],
                "ratio_l": left_parent["ratio"],
                "ratio_r": right_parent["ratio"],
                "tanh_saturation_ratio": 0.5
                * (
                    (torch.tanh(left_parent["raw_delta"]).abs() > 0.98).float().mean()
                    + (torch.tanh(right_parent["raw_delta"]).abs() > 0.98).float().mean()
                ),
            }

        for view_key, parent_view in [
            ("lmain", left_parent),
            ("rmain", right_parent),
        ]:
            view = data[view_key]
            view["xyz"] = parent_view["xyz"]
            view["rot_maps"] = parent_view["rot_maps"]
            view["scale_maps"] = parent_view["scale_maps"]
            view["opacity_maps"] = parent_view["opacity_maps"]

            if "mask" in view:
                valid = view["mask"][:, :1] > 0.5
            else:
                valid = torch.ones(
                    bsz,
                    1,
                    height,
                    width,
                    dtype=torch.bool,
                    device=parent_view["xyz"].device,
                )
            view["pts_valid"] = valid.view(bsz, -1)

        data["metric_depth_l"] = d_metric1
        data["metric_depth_r"] = d_metric2
        data["final_depth_l"] = d_final1
        data["final_depth_r"] = d_final2
        data["log_scale_l"] = log_s1
        data["log_scale_r"] = log_s2
        data["novel_view"]["scale_regular"] = torch.mean(parent["lr"]["scale_maps"])
        if self.use_wgs and self.wgs_runtime_enabled:
            reproj_l, _ = reprojection_residual_map(d_final1, d_final2, intr1, extr1, intr2, extr2)
            split_prior, split_components = fused_split_prior(
                f_mono1,
                d_final1,
                rgb=(img1 * 0.5 + 0.5).clamp(0.0, 1.0),
                reproj_residual=reproj_l,
                feature_weight=self.wgs_feature_weight,
                rgb_weight=self.wgs_rgb_weight,
                depth_weight=self.wgs_depth_weight,
                reprojection_weight=self.wgs_reprojection_weight,
                return_components=True,
            )

            if self.wgs_version == "soft":
                reproj_r, _ = reprojection_residual_map(d_final2, d_final1, intr2, extr2, intr1, extr1)
                split_prior_r, split_components_r = fused_split_prior(
                    f_mono2,
                    d_final2,
                    rgb=(img2 * 0.5 + 0.5).clamp(0.0, 1.0),
                    reproj_residual=reproj_r,
                    feature_weight=self.wgs_feature_weight,
                    rgb_weight=self.wgs_rgb_weight,
                    depth_weight=self.wgs_depth_weight,
                    reprojection_weight=self.wgs_reprojection_weight,
                    return_components=True,
                )
                left_soft = self.wgs_soft_modulator(
                    split_prior,
                    data["lmain"]["scale_maps"],
                    data["lmain"]["opacity_maps"],
                )
                right_soft = self.wgs_soft_modulator(
                    split_prior_r,
                    data["rmain"]["scale_maps"],
                    data["rmain"]["opacity_maps"],
                )
                data["lmain"]["scale_maps"] = left_soft["scale"]
                data["lmain"]["opacity_maps"] = left_soft["opacity"]
                data["rmain"]["scale_maps"] = right_soft["scale"]
                data["rmain"]["opacity_maps"] = right_soft["opacity"]
                gamma = left_soft["gamma"]
                data["wgs"] = {
                    "split_prior": split_prior,
                    "split_components": split_components,
                    "split_components_r": split_components_r,
                    "gamma": gamma,
                    "gamma_r": right_soft["gamma"],
                    "child_opacity": left_soft["opacity"],
                    "child_scale": left_soft["scale"],
                    "child_count": 0,
                    "split_ratio_actual": 0.0,
                    "parent_count": int(data["lmain"]["xyz"].shape[1] + data["rmain"]["xyz"].shape[1]),
                    "version": self.wgs_version,
                    "budget_loss": 0.0,
                    "p_split_mean": float(gamma.detach().mean().cpu()),
                    "gamma_mean": float(gamma.detach().mean().cpu()),
                    "gamma_sparsity": gamma.mean(),
                    "gamma_scale_reg": (gamma * data["lmain"]["scale_maps"].mean(dim=1, keepdim=True)).mean(),
                    "reprojection_residual": reproj_l,
                }
                data["novel_view"]["scale_regular"] = 0.5 * (
                    data["lmain"]["scale_maps"].mean() + data["rmain"]["scale_maps"].mean()
                )
                return data

            if self.wgs_version == "learned":
                p_split = self.wgs_split_head(
                    f_mono1,
                    split_prior,
                    data["lmain"]["opacity_maps"],
                    data["lmain"]["scale_maps"],
                    split_components["depth_gradient"],
                )
                budget_loss = split_budget_loss(p_split, self.wgs_split_ratio)
            else:
                p_split = split_prior
                budget_loss = split_prior.new_tensor(0.0)
            split_mask_4d = topk_split_mask(p_split, split_ratio=self.wgs_split_ratio)
            split_mask = split_mask_4d.view(bsz, -1)
            parent_pack = pack_parent_gaussians(data)
            parent_uv = torch.stack(
                torch.meshgrid(
                    torch.arange(width, device=img1.device, dtype=img1.dtype),
                    torch.arange(height, device=img1.device, dtype=img1.dtype),
                    indexing="ij",
                ),
                dim=-1,
            ).transpose(0, 1).reshape(1, height * width, 2).expand(bsz, -1, -1)
            parent_depth = d_final1.view(bsz, -1, 1)
            parent_pack_left = {
                "uv": parent_uv,
                "depth": parent_depth,
                "xyz": data["lmain"]["xyz"],
                "rotation": data["lmain"]["rot_maps"].permute(0, 2, 3, 1).reshape(bsz, -1, 4),
                "scale": data["lmain"]["scale_maps"].permute(0, 2, 3, 1).reshape(bsz, -1, 3),
                "opacity": data["lmain"]["opacity_maps"].permute(0, 2, 3, 1).reshape(bsz, -1, 1),
                "rgb": (data["lmain"]["img"].permute(0, 2, 3, 1).reshape(bsz, -1, 3) * 0.5 + 0.5).clamp(0.0, 1.0),
            }
            child_pack = self.wgs_child_generator(
                parent_pack_left,
                split_mask,
                intr1,
                extr1,
            )
            child_render_pack = {
                "xyz": child_pack["xyz"],
                "rgb": child_pack["rgb"],
                "rotation": child_pack["rotation"],
                "scale": child_pack["scale"],
                "opacity": child_pack["opacity"],
                "valid": child_pack["child_mask"],
            }
            child_opacity = child_pack["opacity"]
            child_scale = child_pack["scale"]
            child_opacity_map = torch.zeros_like(data["lmain"]["opacity_maps"])
            child_scale_map = torch.zeros_like(data["lmain"]["scale_maps"])
            if child_opacity.numel():
                flat_opacity = child_opacity_map.view(bsz, 1, -1)
                flat_scale = child_scale_map.view(bsz, 3, -1)
                for batch_idx in range(bsz):
                    parent_idx = child_pack["parent_index"][batch_idx]
                    valid_child = child_pack["child_mask"][batch_idx]
                    if valid_child.any():
                        selected = parent_idx[valid_child]
                        flat_opacity[batch_idx, :, selected] = child_opacity[batch_idx, valid_child].transpose(0, 1)
                        flat_scale[batch_idx, :, selected] = child_scale[batch_idx, valid_child].transpose(0, 1)
            data["wgs"] = {
                "split_prior": split_prior,
                "split_components": split_components,
                "p_split": p_split,
                "split_mask": split_mask,
                "child_opacity": child_opacity_map,
                "child_scale": child_scale_map,
                "child_xyz": child_pack["xyz"],
                "child_rgb": child_pack["rgb"],
                "child_valid": child_pack["child_mask"],
                "child_parent_index": child_pack["parent_index"],
                "child_count": int(child_pack["xyz"].shape[1]),
                "split_ratio_actual": float(split_mask.float().mean().item()),
                "parent_count": int(parent_pack["xyz"].shape[1]),
                "version": self.wgs_version,
                "budget_loss": float(budget_loss.detach().cpu()),
                "p_split_mean": float(p_split.detach().mean().cpu()),
                "reprojection_residual": reproj_l,
            }
            data["novel_view"]["gaussian_pack"] = concat_children(parent_pack, child_render_pack)

        return data

    def count_parameters(self) -> dict[str, int]:
        """统计各子模块参数量。"""
        def count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            "prior_extractor (trainable proj)": count(self.prior_extractor),
            "scale_align_mlp": count(self.scale_align),
            "img_encoder": count(self.img_encoder),
            "gs_parm_regresser": count(self.gs_parm_regresser),
            "total_trainable": count(self),
        }


def detect_t12_mode(ckpt_path: str | None) -> str:
    """
    从 checkpoint 文件中自动检测 ScaleAlignmentMLP 的 t12 编码模式。
    仅用于同系列简化模型的 checkpoint。
    """
    if ckpt_path is None or not os.path.exists(ckpt_path):
        return "log_len"
    try:
        import torch as _torch

        ckpt = _torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt.get("network", ckpt)
        weight = state.get("scale_align.mlp.0.weight")
        if weight is not None:
            in_dim = weight.shape[1]
            mode = "norm" if in_dim in (13, 17) else "log_len"
            print(f"[PAGSplat] 检测到 scale_align 输入维度={in_dim}, t12_mode='{mode}'")
            return mode
    except Exception as exc:
        print(f"[PAGSplat] checkpoint 检测失败 ({exc})，使用默认 t12_mode='log_len'")
    return "log_len"


def build_pag_splat(
    da3_checkpoint: str | None = None,
    da3_model_name: str = "da3-large",
    feat_channels: int = 256,
    feat_stride: int = 4,
    feat_layer: int = 8,
    mlp_hidden: int = 256,
    enc_dims: list[int] | None = None,
    dec_dims: list[int] | None = None,
    head_ch: int = 32,
    scale_max: float = 0.002,
    device: str = "cuda",
    ckpt_path: str | None = None,
    t12_mode: str | None = None,
    gru_iters: int = 3,
    gru_hidden_ch: int = 64,
    rgb_encoder_dims: list[int] | None = None,
    sapd_pipeline: SAPDPipeline | None = None,
    use_bgl: bool = False,
    bgl_delta_max: float = 0.10,
    use_wgs: bool = False,
    wgs_version: str = "deterministic",
    wgs_split_ratio: float = 0.15,
    wgs_feature_weight: float = 0.5,
    wgs_depth_weight: float = 0.5,
    wgs_rgb_weight: float = 0.0,
    wgs_reprojection_weight: float = 0.0,
    wgs_gamma_scale_strength: float = 0.25,
    wgs_gamma_opacity_strength: float = 0.20,
) -> PAGSplat:
    """
    构建简化版 PAGSplat 模型。

    保留原工厂函数入口，内部回退到 GPS+ 风格 GS 参数回归。
    """
    del scale_max, gru_iters, gru_hidden_ch

    enc_dims = enc_dims or [32, 48, 96]
    dec_dims = dec_dims or [48, 64, 96]
    rgb_encoder_dims = rgb_encoder_dims or [32, 48, 96]

    if t12_mode is None:
        t12_mode = detect_t12_mode(ckpt_path)

    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "未找到 depth_anything_3 包，请将 /data/sifang/Depth-Anything-3/src 加入 PYTHONPATH。"
        ) from exc

    if da3_checkpoint is not None:
        da3_api = DepthAnything3.from_pretrained(da3_checkpoint)
    else:
        da3_api = DepthAnything3(model_name=da3_model_name)

    da3_api = da3_api.to(device).eval()

    try:
        for name, param in da3_api.model.backbone.named_parameters():
            if "patch_embed" in name and "weight" in name and param.ndim == 4:
                embed_dim = param.shape[0]
                break
        else:
            embed_dim = 768
    except Exception:
        embed_dim = 768
    print(f"[PAGSplat] embed_dim={embed_dim}, t12_mode='{t12_mode}'")

    model = PAGSplat(
        da3_net=da3_api.model,
        embed_dim=embed_dim,
        feat_channels=feat_channels,
        feat_stride=feat_stride,
        feat_layer=feat_layer,
        mlp_hidden=mlp_hidden,
        rgb_encoder_dims=rgb_encoder_dims,
        gs_encoder_dims=enc_dims,
        gs_decoder_dims=dec_dims,
        head_dim=head_ch,
        t12_mode=t12_mode,
        sapd_pipeline=sapd_pipeline,
        use_bgl=use_bgl,
        bgl_delta_max=bgl_delta_max,
        use_wgs=use_wgs,
        wgs_version=wgs_version,
        wgs_split_ratio=wgs_split_ratio,
        wgs_feature_weight=wgs_feature_weight,
        wgs_depth_weight=wgs_depth_weight,
        wgs_rgb_weight=wgs_rgb_weight,
        wgs_reprojection_weight=wgs_reprojection_weight,
        wgs_gamma_scale_strength=wgs_gamma_scale_strength,
        wgs_gamma_opacity_strength=wgs_gamma_opacity_strength,
    ).to(device)
    return model
