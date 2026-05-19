from __future__ import annotations

import torch


def _as_batched_matrix(matrix: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if matrix.dim() == 2:
        return matrix.unsqueeze(0), True
    return matrix, False


def _match_batch(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(f"cannot broadcast batch {tensor.shape[0]} to {batch_size}")


def world_to_camera(points_world: torch.Tensor, extr: torch.Tensor) -> torch.Tensor:
    """Transform world points to camera coordinates using a world-to-camera matrix."""
    extr_b, squeeze = _as_batched_matrix(extr)
    points = points_world.unsqueeze(0) if points_world.dim() == 2 else points_world
    extr_b = _match_batch(extr_b.to(device=points.device, dtype=points.dtype), points.shape[0])
    ones = torch.ones(*points.shape[:-1], 1, device=points.device, dtype=points.dtype)
    points_h = torch.cat([points, ones], dim=-1)
    points_cam_h = torch.matmul(points_h, extr_b.transpose(-1, -2))
    points_cam = points_cam_h[..., :3]
    return points_cam.squeeze(0) if squeeze and points_world.dim() == 2 else points_cam


def camera_to_world(points_cam: torch.Tensor, extr: torch.Tensor) -> torch.Tensor:
    """Transform camera points to world coordinates using inverse extrinsics."""
    extr_b, squeeze = _as_batched_matrix(extr)
    points = points_cam.unsqueeze(0) if points_cam.dim() == 2 else points_cam
    extr_b = _match_batch(extr_b.to(device=points.device, dtype=points.dtype), points.shape[0])
    inv_extr = torch.linalg.inv(extr_b)
    ones = torch.ones(*points.shape[:-1], 1, device=points.device, dtype=points.dtype)
    points_h = torch.cat([points, ones], dim=-1)
    points_world_h = torch.matmul(points_h, inv_extr.transpose(-1, -2))
    points_world = points_world_h[..., :3]
    return points_world.squeeze(0) if squeeze and points_cam.dim() == 2 else points_world


def project_points(
    points_world: torch.Tensor,
    intr: torch.Tensor,
    extr: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project world points to pixel coordinates."""
    intr_b, squeeze_intr = _as_batched_matrix(intr)
    points = points_world.unsqueeze(0) if points_world.dim() == 2 else points_world
    points_cam = world_to_camera(points, extr)
    intr_b = _match_batch(intr_b.to(device=points.device, dtype=points.dtype), points.shape[0])
    points_img = torch.matmul(points_cam, intr_b.transpose(-1, -2))
    depth = points_cam[..., 2]
    valid = depth > eps
    uv = points_img[..., :2] / depth.clamp_min(eps).unsqueeze(-1)
    return (uv.squeeze(0), depth.squeeze(0), valid.squeeze(0)) if squeeze_intr and points_world.dim() == 2 else (uv, depth, valid)


def unproject_pixels(
    uv: torch.Tensor,
    depth: torch.Tensor,
    intr: torch.Tensor,
    extr: torch.Tensor,
) -> torch.Tensor:
    """Unproject pixel coordinates and depths to world coordinates."""
    intr_b, squeeze_intr = _as_batched_matrix(intr)
    uv_b = uv.unsqueeze(0) if uv.dim() == 2 else uv
    depth_b = depth.unsqueeze(0) if depth.dim() == 1 else depth
    intr_b = _match_batch(intr_b.to(device=uv_b.device, dtype=uv_b.dtype), uv_b.shape[0])
    inv_intr = torch.linalg.inv(intr_b)
    ones = torch.ones(*uv_b.shape[:-1], 1, device=uv_b.device, dtype=uv_b.dtype)
    pixels_h = torch.cat([uv_b, ones], dim=-1)
    rays = torch.matmul(pixels_h, inv_intr.transpose(-1, -2))
    points_cam = rays * depth_b.unsqueeze(-1)
    points_world = camera_to_world(points_cam, extr)
    return points_world.squeeze(0) if squeeze_intr and uv.dim() == 2 else points_world


def make_pixel_grid(
    height: int,
    width: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create an [H,W,2] pixel grid in (u,v) order."""
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1)


def depth_map_to_world(
    depth: torch.Tensor,
    intr: torch.Tensor,
    extr: torch.Tensor,
) -> torch.Tensor:
    """Convert a depth map [B,1,H,W] to flattened world points [B,H*W,3]."""
    batch_size, _, height, width = depth.shape
    grid = make_pixel_grid(height, width, device=depth.device, dtype=depth.dtype)
    uv = grid.view(1, height * width, 2).expand(batch_size, -1, -1)
    z = depth.view(batch_size, height * width)
    return unproject_pixels(uv, z, intr, extr)

