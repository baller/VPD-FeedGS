from __future__ import annotations

import torch
import torch.nn.functional as F


def _normalize_depth_map(depth: torch.Tensor) -> torch.Tensor:
    if depth.dim() == 2:
        return depth.unsqueeze(0).unsqueeze(0)
    if depth.dim() == 3:
        return depth.unsqueeze(0)
    if depth.dim() == 4:
        return depth
    raise ValueError(f"unsupported depth shape: {tuple(depth.shape)}")


def sample_depth_at_uv(depth: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample a single depth map at pixel coordinates in (u, v)."""
    depth_b = _normalize_depth_map(depth)
    if depth_b.shape[0] != 1:
        raise ValueError("sample_depth_at_uv currently expects a single depth map")
    height, width = depth_b.shape[-2:]
    uv = uv.to(device=depth_b.device, dtype=depth_b.dtype)
    x = uv[:, 0] / max(width - 1, 1) * 2.0 - 1.0
    y = uv[:, 1] / max(height - 1, 1) * 2.0 - 1.0
    grid = torch.stack([x, y], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(depth_b, grid, mode="bilinear", align_corners=True)
    return sampled.view(-1)


def _fit_affine(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ones = torch.ones_like(x)
    design = torch.stack([x, ones], dim=1)
    solution = torch.linalg.lstsq(design, y.unsqueeze(1)).solution[:2, 0]
    return solution[0], solution[1]


def _target_from_depth(z_anchor: torch.Tensor, space: str) -> torch.Tensor:
    if space == "inverse_depth":
        return 1.0 / z_anchor.clamp_min(1e-6)
    if space == "depth":
        return z_anchor
    if space == "log_depth":
        return torch.log(z_anchor.clamp_min(1e-6))
    raise ValueError(f"unsupported affine calibration space: {space}")


def _pseudo_from_affine(d_rel: torch.Tensor, a: torch.Tensor, b: torch.Tensor, space: str) -> torch.Tensor:
    fitted = a * d_rel + b
    if space == "inverse_depth":
        return 1.0 / fitted.clamp_min(1e-6)
    if space == "depth":
        return fitted.clamp_min(1e-6)
    if space == "log_depth":
        return torch.exp(fitted).clamp_min(1e-6)
    raise ValueError(f"unsupported affine calibration space: {space}")


def robust_affine_depth_calibration(
    d_rel: torch.Tensor,
    uv_anchor: torch.Tensor,
    z_anchor: torch.Tensor,
    space: str = "inverse_depth",
    ransac_iters: int = 128,
    inlier_thresh: float = 0.03,
    min_inliers: int = 32,
) -> dict[str, torch.Tensor | float | int | bool]:
    """Fit d_rel to sparse metric depth anchors with a robust affine model."""
    d_rel_b = _normalize_depth_map(d_rel)
    uv_anchor = uv_anchor.to(device=d_rel_b.device, dtype=d_rel_b.dtype)
    z_anchor = z_anchor.to(device=d_rel_b.device, dtype=d_rel_b.dtype).view(-1)

    valid = torch.isfinite(uv_anchor).all(dim=1) & torch.isfinite(z_anchor) & (z_anchor > 1e-6)
    height, width = d_rel_b.shape[-2:]
    valid = valid & (uv_anchor[:, 0] >= 0) & (uv_anchor[:, 0] <= width - 1)
    valid = valid & (uv_anchor[:, 1] >= 0) & (uv_anchor[:, 1] <= height - 1)
    uv = uv_anchor[valid]
    z = z_anchor[valid]

    empty_mask = torch.zeros_like(z_anchor, dtype=torch.bool)
    if uv.shape[0] < max(2, min_inliers):
        return {
            "d_pseudo": d_rel_b.clone(),
            "a": 1.0,
            "b": 0.0,
            "inlier_mask": empty_mask,
            "inlier_ratio": 0.0,
            "num_inliers": 0,
            "success": False,
        }

    x = sample_depth_at_uv(d_rel_b, uv)
    y = _target_from_depth(z, space)
    finite = torch.isfinite(x) & torch.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.shape[0] < max(2, min_inliers):
        return {
            "d_pseudo": d_rel_b.clone(),
            "a": 1.0,
            "b": 0.0,
            "inlier_mask": empty_mask,
            "inlier_ratio": 0.0,
            "num_inliers": 0,
            "success": False,
        }

    best_inliers = torch.zeros_like(x, dtype=torch.bool)
    best_error = torch.full((), float("inf"), device=x.device, dtype=x.dtype)
    generator = torch.Generator(device=x.device)
    generator.manual_seed(20260517)

    for _ in range(max(int(ransac_iters), 1)):
        if x.shape[0] == 2:
            indices = torch.arange(2, device=x.device)
        else:
            indices = torch.randperm(x.shape[0], generator=generator, device=x.device)[:2]
        if torch.abs(x[indices[0]] - x[indices[1]]) < 1e-8:
            continue
        a_cand, b_cand = _fit_affine(x[indices], y[indices])
        residual = torch.abs((a_cand * x + b_cand) - y)
        inliers = residual < inlier_thresh
        num = int(inliers.sum().item())
        if num == 0:
            continue
        mean_error = residual[inliers].mean()
        if num > int(best_inliers.sum().item()) or (
            num == int(best_inliers.sum().item()) and mean_error < best_error
        ):
            best_inliers = inliers
            best_error = mean_error

    if int(best_inliers.sum().item()) >= max(2, min_inliers):
        a, b = _fit_affine(x[best_inliers], y[best_inliers])
    else:
        a, b = _fit_affine(x, y)
        residual = torch.abs((a * x + b) - y)
        best_inliers = residual < inlier_thresh

    num_inliers = int(best_inliers.sum().item())
    success = num_inliers >= min_inliers
    d_pseudo = _pseudo_from_affine(d_rel_b, a, b, space)

    inlier_mask = empty_mask.clone()
    original_valid_indices = torch.nonzero(valid, as_tuple=False).view(-1)
    finite_indices = original_valid_indices[finite]
    inlier_mask[finite_indices] = best_inliers

    return {
        "d_pseudo": d_pseudo,
        "a": float(a.detach().cpu()),
        "b": float(b.detach().cpu()),
        "inlier_mask": inlier_mask,
        "inlier_ratio": float(num_inliers / max(int(valid.sum().item()), 1)),
        "num_inliers": num_inliers,
        "success": bool(success),
    }

