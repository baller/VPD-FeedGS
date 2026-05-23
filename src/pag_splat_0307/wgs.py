from __future__ import annotations

import torch
from torch import nn

from saw_splat.render import concat_children
from saw_splat.wgs import (
    BudgetLossScheduler,
    ConstrainedChildGenerator,
    SplitHead,
    fused_split_prior,
    split_budget_loss,
    topk_split_mask,
)


def _flatten_map(tensor: torch.Tensor, channels: int) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor
    if tensor.dim() != 4:
        raise ValueError(f"expected [B,N,{channels}] or [B,{channels},H,W], got {tuple(tensor.shape)}")
    return tensor.permute(0, 2, 3, 1).reshape(tensor.shape[0], -1, channels)


def _valid_mask(view: dict, height: int, width: int) -> torch.Tensor:
    if "mask" not in view:
        batch_size = view["img"].shape[0]
        return torch.ones(batch_size, height * width, dtype=torch.bool, device=view["img"].device)
    mask = view["mask"][:, :1]
    if mask.shape[-2:] != (height, width):
        mask = torch.nn.functional.interpolate(mask.float(), size=(height, width), mode="nearest")
    return (mask > 0.5).view(mask.shape[0], -1)


def _pack_pag0307_parents(data: dict, min_opacity: float = 0.0) -> dict:
    batch_size = data["lmain"]["img"].shape[0]
    per_view_batches = []
    for view_key in ["lmain", "rmain"]:
        view = data[view_key]
        height, width = view["img"].shape[-2:]
        xyz = view["xyz"]
        rgb = view.get("color_map", view["img"] * 0.5 + 0.5)
        rgb = rgb.permute(0, 2, 3, 1).reshape(batch_size, -1, 3).clamp(0.0, 1.0)
        rot = _flatten_map(view["rot"], 4)
        scale = _flatten_map(view["scale"], 3)
        opacity = _flatten_map(view["opacity"], 1)
        valid = _valid_mask(view, height, width)
        if min_opacity > 0:
            valid = valid & (opacity[..., 0] > float(min_opacity))

        batch_entries = []
        for batch_idx in range(batch_size):
            keep = valid[batch_idx]
            batch_entries.append(
                {
                    "xyz": xyz[batch_idx, keep],
                    "rgb": rgb[batch_idx, keep],
                    "rotation": rot[batch_idx, keep],
                    "scale": scale[batch_idx, keep],
                    "opacity": opacity[batch_idx, keep],
                    "valid": torch.ones(int(keep.sum().item()), dtype=torch.bool, device=xyz.device),
                }
            )
        per_view_batches.append(batch_entries)

    packed = {key: [] for key in ["xyz", "rgb", "rotation", "scale", "opacity", "valid"]}
    for batch_idx in range(batch_size):
        max_count = max(entry[batch_idx]["xyz"].shape[0] for entry in per_view_batches)
        for key in packed:
            per_view_tensors = []
            for view_batches in per_view_batches:
                value = view_batches[batch_idx][key]
                if value.shape[0] < max_count:
                    pad_shape = (max_count - value.shape[0],) + value.shape[1:]
                    pad = torch.zeros(*pad_shape, device=value.device, dtype=value.dtype)
                    value = torch.cat([value, pad], dim=0)
                per_view_tensors.append(value)
            packed[key].append(torch.cat(per_view_tensors, dim=0))

    return {key: torch.stack(value_list, dim=0) for key, value_list in packed.items()}


class PAGSplat0307WGS(nn.Module):
    def __init__(
        self,
        enabled: bool = False,
        version: str = "deterministic",
        split_ratio: float = 0.15,
        feature_weight: float = 0.5,
        depth_weight: float = 0.5,
        reprojection_weight: float = 0.2,
        child_uv_radius: float = 0.5,
        child_log_depth_delta: float = 0.05,
        child_opacity_scale: float = 0.5,
        min_opacity: float = 0.0,
        parent_feat_channels: int = 256,
        learned_start_step: int = 0,
        learned_ramp_steps: int = 0,
        budget_weight: float = 0.01,
        budget_warmup_steps: int = 0,
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.version = str(version)
        self.split_ratio = float(split_ratio)
        self.feature_weight = float(feature_weight)
        self.depth_weight = float(depth_weight)
        self.reprojection_weight = float(reprojection_weight)
        self.min_opacity = float(min_opacity)
        self.learned_start_step = int(learned_start_step)
        self.learned_ramp_steps = int(learned_ramp_steps)
        self.budget_scheduler = BudgetLossScheduler(
            target_weight=float(budget_weight),
            warmup_steps=int(learned_start_step),
            ramp_steps=int(budget_warmup_steps),
        )
        self.split_head = SplitHead(parent_feat_channels=parent_feat_channels)
        self.child_generator = ConstrainedChildGenerator(
            uv_radius=child_uv_radius,
            log_depth_delta=child_log_depth_delta,
            opacity_scale=child_opacity_scale,
        )

    def _learned_gate(self, global_step: int | None) -> float:
        if self.version != "learned":
            return 0.0
        step = 0 if global_step is None else max(int(global_step), 0)
        if step < self.learned_start_step:
            return 0.0
        if self.learned_ramp_steps <= 0:
            return 1.0
        progress = (step - self.learned_start_step) / max(float(self.learned_ramp_steps), 1.0)
        return max(0.0, min(progress, 1.0))

    def forward(
        self,
        data: dict,
        *,
        prior_feat_l: torch.Tensor,
        d_metric_l: torch.Tensor,
        d_final_l: torch.Tensor,
        intr_l: torch.Tensor,
        extr_l: torch.Tensor,
        reproj_residual_l: torch.Tensor | None = None,
        global_step: int | None = None,
    ) -> dict:
        if not self.enabled:
            return data

        batch_size, _, height, width = d_final_l.shape
        split_prior, prior_components = fused_split_prior(
            prior_feat_l,
            d_metric_l,
            reproj_residual=reproj_residual_l,
            feature_weight=self.feature_weight,
            depth_weight=self.depth_weight,
            reprojection_weight=self.reprojection_weight,
            return_components=True,
        )

        if self.version == "learned":
            depth_grad = prior_components["depth_gradient"]
            opacity = data["lmain"]["opacity"].permute(0, 2, 1).reshape(batch_size, 1, height, width)
            scale = data["lmain"]["scale"].permute(0, 2, 1).reshape(batch_size, 3, height, width)
            p_head = self.split_head(prior_feat_l, split_prior, opacity, scale, depth_grad)
            learned_gate = self._learned_gate(global_step)
            if learned_gate < 1.0:
                p_split = split_prior * (1.0 - learned_gate) + p_head * learned_gate
            else:
                p_split = p_head
            budget_loss = split_budget_loss(p_head, self.split_ratio)
            budget_loss_weighted = self.budget_scheduler.loss(budget_loss, global_step)
            budget_weight_effective = self.budget_scheduler.weight_at(global_step)
        else:
            learned_gate = 0.0
            p_split = split_prior
            budget_loss = split_prior.new_tensor(0.0)
            budget_loss_weighted = budget_loss
            budget_weight_effective = 0.0

        split_mask = topk_split_mask(p_split, split_ratio=self.split_ratio).view(batch_size, -1)
        parent_uv = torch.stack(
            torch.meshgrid(
                torch.arange(width, device=d_final_l.device, dtype=d_final_l.dtype),
                torch.arange(height, device=d_final_l.device, dtype=d_final_l.dtype),
                indexing="ij",
            ),
            dim=-1,
        ).transpose(0, 1).reshape(1, height * width, 2).expand(batch_size, -1, -1)

        left = data["lmain"]
        parent_pack_left = {
            "uv": parent_uv,
            "depth": d_final_l.view(batch_size, -1, 1),
            "xyz": left["xyz"],
            "rotation": _flatten_map(left["rot"], 4),
            "scale": _flatten_map(left["scale"], 3),
            "opacity": _flatten_map(left["opacity"], 1),
            "rgb": left.get("color_map", left["img"] * 0.5 + 0.5)
            .permute(0, 2, 3, 1)
            .reshape(batch_size, -1, 3)
            .clamp(0.0, 1.0),
        }
        child_pack = self.child_generator(parent_pack_left, split_mask, intr_l, extr_l)
        child_render_pack = {
            "xyz": child_pack["xyz"],
            "rgb": child_pack["rgb"],
            "rotation": child_pack["rotation"],
            "scale": child_pack["scale"],
            "opacity": child_pack["opacity"],
            "valid": child_pack["child_mask"],
        }
        parent_render_pack = _pack_pag0307_parents(data, min_opacity=self.min_opacity)
        data["novel_view"]["gaussian_pack"] = concat_children(parent_render_pack, child_render_pack)

        child_opacity_map = torch.zeros(batch_size, 1, height, width, device=d_final_l.device, dtype=d_final_l.dtype)
        child_scale_map = torch.zeros(batch_size, 3, height, width, device=d_final_l.device, dtype=d_final_l.dtype)
        if child_pack["opacity"].numel():
            flat_opacity = child_opacity_map.view(batch_size, 1, -1)
            flat_scale = child_scale_map.view(batch_size, 3, -1)
            for batch_idx in range(batch_size):
                valid_child = child_pack["child_mask"][batch_idx]
                if valid_child.any():
                    selected = child_pack["parent_index"][batch_idx, valid_child]
                    flat_opacity[batch_idx, :, selected] = child_pack["opacity"][batch_idx, valid_child].transpose(0, 1)
                    flat_scale[batch_idx, :, selected] = child_pack["scale"][batch_idx, valid_child].transpose(0, 1)

        data["wgs"] = {
            "split_prior": split_prior,
            "split_prior_components": prior_components,
            "p_split": p_split,
            "split_mask": split_mask,
            "child_opacity": child_opacity_map,
            "child_scale": child_scale_map,
            "child_count": int(child_pack["xyz"].shape[1]),
            "split_ratio_actual": float(split_mask.float().mean().item()),
            "parent_count": int(parent_render_pack["xyz"].shape[1]),
            "version": self.version,
            "learned_gate": float(learned_gate),
            "budget_weight_effective": float(budget_weight_effective),
            "budget_loss_tensor": budget_loss,
            "budget_loss_weighted_tensor": budget_loss_weighted,
            "budget_loss": float(budget_loss.detach().cpu()),
            "budget_loss_weighted": float(budget_loss_weighted.detach().cpu()),
            "p_split_mean": float(p_split.detach().mean().cpu()),
        }
        return data
