from __future__ import annotations

import torch
from torch import nn

from saw_splat.utils.camera import unproject_pixels


def _normalize_quaternion(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def _to_4x4(extr: torch.Tensor) -> torch.Tensor:
    if extr.shape[-2:] == (4, 4):
        return extr
    if extr.shape[-2:] == (3, 4):
        bottom = torch.zeros(*extr.shape[:-2], 1, 4, device=extr.device, dtype=extr.dtype)
        bottom[..., 0, 3] = 1.0
        return torch.cat([extr, bottom], dim=-2)
    raise ValueError(f"unsupported extrinsic shape: {tuple(extr.shape)}")


class ConstrainedChildGenerator(nn.Module):
    def __init__(self, uv_radius: float = 0.5, log_depth_delta: float = 0.05, opacity_scale: float = 0.5):
        super().__init__()
        self.uv_radius = float(uv_radius)
        self.log_depth_delta = float(log_depth_delta)
        self.opacity_scale = float(opacity_scale)

    def forward(self, parents: dict, split_mask: torch.Tensor, intr: torch.Tensor, extr: torch.Tensor) -> dict:
        if split_mask.dim() != 2:
            raise ValueError(f"expected split_mask [B,N], got {tuple(split_mask.shape)}")

        batch_size, num_parents = split_mask.shape
        child_batches = []
        for batch_idx in range(batch_size):
            parent_idx = torch.nonzero(split_mask[batch_idx], as_tuple=False).flatten()
            if parent_idx.numel() == 0:
                child_batches.append(self._empty_child_pack(parents, batch_idx))
                continue
            child_batches.append(
                self._build_child_pack(
                    parents,
                    batch_idx=batch_idx,
                    parent_idx=parent_idx,
                    intr=intr[batch_idx : batch_idx + 1],
                    extr=_to_4x4(extr[batch_idx : batch_idx + 1]),
                )
            )

        return self._stack_child_batches(child_batches, batch_size)

    def _build_child_pack(
        self,
        parents: dict,
        batch_idx: int,
        parent_idx: torch.Tensor,
        intr: torch.Tensor,
        extr: torch.Tensor,
    ) -> dict:
        uv_parent = parents["uv"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        depth_parent = parents["depth"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        xyz_parent = parents["xyz"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        rot_parent = parents["rotation"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        scale_parent = parents["scale"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        opacity_parent = parents["opacity"][batch_idx : batch_idx + 1].index_select(1, parent_idx)
        rgb_parent = parents["rgb"][batch_idx : batch_idx + 1].index_select(1, parent_idx)

        raw_duv = torch.zeros_like(uv_parent)
        raw_dlog = torch.zeros_like(depth_parent)
        raw_scale = torch.zeros_like(scale_parent)
        raw_alpha = torch.zeros_like(opacity_parent)
        raw_rot = torch.zeros_like(rot_parent)
        raw_rgb = torch.zeros_like(rgb_parent)

        duv = self.uv_radius * torch.tanh(raw_duv)
        dlog = self.log_depth_delta * torch.tanh(raw_dlog)
        uv_child = uv_parent + duv
        depth_child = depth_parent * torch.exp(dlog)

        xyz_child = unproject_pixels(
            uv_child,
            depth_child.squeeze(-1),
            intr,
            extr,
        )

        scale_child = scale_parent * torch.sigmoid(raw_scale)
        opacity_child = opacity_parent * torch.sigmoid(raw_alpha) * self.opacity_scale
        rotation_child = _normalize_quaternion(rot_parent + raw_rot)
        rgb_child = (rgb_parent + 0.05 * torch.tanh(raw_rgb)).clamp(0.0, 1.0)

        return {
            "uv": uv_child,
            "depth": depth_child,
            "xyz": xyz_child,
            "rotation": rotation_child,
            "scale": scale_child,
            "opacity": opacity_child,
            "rgb": rgb_child,
            "parent_index": parent_idx.view(1, -1),
            "child_mask": torch.ones(1, parent_idx.numel(), dtype=torch.bool, device=uv_child.device),
        }

    def _empty_child_pack(self, parents: dict, batch_idx: int) -> dict:
        device = parents["uv"].device
        dtype = parents["uv"].dtype
        return {
            "uv": torch.zeros(1, 0, 2, device=device, dtype=dtype),
            "depth": torch.zeros(1, 0, 1, device=device, dtype=parents["depth"].dtype),
            "xyz": torch.zeros(1, 0, 3, device=device, dtype=parents["xyz"].dtype),
            "rotation": torch.zeros(1, 0, 4, device=device, dtype=parents["rotation"].dtype),
            "scale": torch.zeros(1, 0, 3, device=device, dtype=parents["scale"].dtype),
            "opacity": torch.zeros(1, 0, 1, device=device, dtype=parents["opacity"].dtype),
            "rgb": torch.zeros(1, 0, 3, device=device, dtype=parents["rgb"].dtype),
            "parent_index": torch.zeros(1, 0, dtype=torch.long, device=device),
            "child_mask": torch.zeros(1, 0, dtype=torch.bool, device=device),
        }

    def _stack_child_batches(self, child_batches: list[dict], batch_size: int) -> dict:
        max_children = max(batch["uv"].shape[1] for batch in child_batches) if child_batches else 0
        if max_children == 0:
            ref = child_batches[0] if child_batches else None
            if ref is None:
                raise ValueError("cannot build child pack from empty batch list")
            return {
                "uv": torch.zeros(batch_size, 0, 2, device=ref["uv"].device, dtype=ref["uv"].dtype),
                "depth": torch.zeros(batch_size, 0, 1, device=ref["depth"].device, dtype=ref["depth"].dtype),
                "xyz": torch.zeros(batch_size, 0, 3, device=ref["xyz"].device, dtype=ref["xyz"].dtype),
                "rotation": torch.zeros(batch_size, 0, 4, device=ref["rotation"].device, dtype=ref["rotation"].dtype),
                "scale": torch.zeros(batch_size, 0, 3, device=ref["scale"].device, dtype=ref["scale"].dtype),
                "opacity": torch.zeros(batch_size, 0, 1, device=ref["opacity"].device, dtype=ref["opacity"].dtype),
                "rgb": torch.zeros(batch_size, 0, 3, device=ref["rgb"].device, dtype=ref["rgb"].dtype),
                "parent_index": torch.zeros(batch_size, 0, dtype=torch.long, device=ref["parent_index"].device),
                "child_mask": torch.zeros(batch_size, 0, dtype=torch.bool, device=ref["child_mask"].device),
            }

        keys = ["uv", "depth", "xyz", "rotation", "scale", "opacity", "rgb"]
        stacked = {}
        for key in keys:
            template = child_batches[0][key]
            padded = []
            for batch in child_batches:
                value = batch[key]
                if value.shape[1] < max_children:
                    pad_shape = list(value.shape)
                    pad_shape[1] = max_children - value.shape[1]
                    pad = torch.zeros(*pad_shape, device=value.device, dtype=value.dtype)
                    value = torch.cat([value, pad], dim=1)
                padded.append(value)
            stacked[key] = torch.cat(padded, dim=0).to(device=template.device, dtype=template.dtype)

        parent_index = []
        child_mask = []
        for batch in child_batches:
            idx = batch["parent_index"]
            if idx.shape[1] < max_children:
                pad = torch.full(
                    (1, max_children - idx.shape[1]),
                    -1,
                    device=idx.device,
                    dtype=idx.dtype,
                )
                idx = torch.cat([idx, pad], dim=1)
            parent_index.append(idx)

            mask = batch["child_mask"]
            if mask.shape[1] < max_children:
                pad = torch.zeros(
                    1,
                    max_children - mask.shape[1],
                    device=mask.device,
                    dtype=mask.dtype,
                )
                mask = torch.cat([mask, pad], dim=1)
            child_mask.append(mask)

        stacked["parent_index"] = torch.cat(parent_index, dim=0)
        stacked["child_mask"] = torch.cat(child_mask, dim=0)
        return stacked
