from __future__ import annotations

import torch
import torch.nn.functional as F

from saw_splat.utils.camera import depth_map_to_world, project_points


def _to_4x4(extr: torch.Tensor) -> torch.Tensor:
    if extr.shape[-2:] == (4, 4):
        return extr
    if extr.shape[-2:] == (3, 4):
        bottom = torch.zeros(*extr.shape[:-2], 1, 4, device=extr.device, dtype=extr.dtype)
        bottom[..., 0, 3] = 1.0
        return torch.cat([extr, bottom], dim=-2)
    raise ValueError(f"unsupported extrinsic shape: {tuple(extr.shape)}")


def _sample_depth_batched(depth: torch.Tensor, uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, _, height, width = depth.shape
    x = uv[..., 0] / max(width - 1, 1) * 2.0 - 1.0
    y = uv[..., 1] / max(height - 1, 1) * 2.0 - 1.0
    grid = torch.stack([x, y], dim=-1).view(batch_size, -1, 1, 2)
    sampled = F.grid_sample(depth, grid, mode="bilinear", align_corners=True).view(batch_size, -1)
    valid = (uv[..., 0] >= 0) & (uv[..., 0] <= width - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= height - 1)
    return sampled, valid


def reprojection_depth_consistency(
    d_i: torch.Tensor,
    d_j: torch.Tensor,
    intr_i: torch.Tensor,
    extr_i: torch.Tensor,
    intr_j: torch.Tensor,
    extr_j: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    extr_i = _to_4x4(extr_i)
    extr_j = _to_4x4(extr_j)
    xyz_i = depth_map_to_world(d_i, intr_i, extr_i)
    uv_j, z_j_projected, in_front = project_points(xyz_i, intr_j, extr_j)
    sampled_j, in_bounds = _sample_depth_batched(d_j, uv_j)
    valid = in_front & in_bounds & (z_j_projected > eps) & (sampled_j > eps)
    if not bool(valid.any()):
        loss = d_i.new_tensor(0.0)
        return loss, {
            "loss/reprojection_depth": 0.0,
            "reprojection/valid_ratio": 0.0,
        }

    diff = torch.abs(
        torch.log(sampled_j[valid].clamp_min(eps))
        - torch.log(z_j_projected[valid].clamp_min(eps))
    )
    loss = diff.mean()
    return loss, {
        "loss/reprojection_depth": float(loss.detach()),
        "reprojection/valid_ratio": float(valid.float().mean().detach()),
    }


def reprojection_residual_map(
    d_i: torch.Tensor,
    d_j: torch.Tensor,
    intr_i: torch.Tensor,
    extr_i: torch.Tensor,
    intr_j: torch.Tensor,
    extr_j: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    extr_i = _to_4x4(extr_i)
    extr_j = _to_4x4(extr_j)
    batch_size, _, height, width = d_i.shape
    xyz_i = depth_map_to_world(d_i, intr_i, extr_i)
    uv_j, z_j_projected, in_front = project_points(xyz_i, intr_j, extr_j)
    sampled_j, in_bounds = _sample_depth_batched(d_j, uv_j)
    valid = in_front & in_bounds & (z_j_projected > eps) & (sampled_j > eps)
    residual = torch.zeros(batch_size, height * width, device=d_i.device, dtype=d_i.dtype)
    diff = torch.abs(
        torch.log(sampled_j.clamp_min(eps))
        - torch.log(z_j_projected.clamp_min(eps))
    )
    residual[valid] = diff[valid]
    return residual.view(batch_size, 1, height, width), valid.view(batch_size, 1, height, width)
