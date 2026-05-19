from __future__ import annotations

import torch

from saw_splat.utils.camera import project_points, world_to_camera


def _projection_matrix(intr: torch.Tensor, extr: torch.Tensor) -> torch.Tensor:
    return intr.to(dtype=extr.dtype, device=extr.device) @ extr[:3, :]


def triangulate_matches(
    pts_i: torch.Tensor,
    pts_j: torch.Tensor,
    intr_i: torch.Tensor,
    extr_i: torch.Tensor,
    intr_j: torch.Tensor,
    extr_j: torch.Tensor,
    min_depth: float = 0.1,
    max_reproj_error: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Triangulate matched pixel coordinates into world points."""
    device = pts_i.device
    dtype = pts_i.dtype
    intr_i = intr_i.to(device=device, dtype=dtype)
    intr_j = intr_j.to(device=device, dtype=dtype)
    extr_i = extr_i.to(device=device, dtype=dtype)
    extr_j = extr_j.to(device=device, dtype=dtype)

    proj_i = _projection_matrix(intr_i, extr_i)
    proj_j = _projection_matrix(intr_j, extr_j)

    xyz_h_list = []
    for uv_i, uv_j in zip(pts_i, pts_j):
        u_i, v_i = uv_i
        u_j, v_j = uv_j
        system = torch.stack(
            [
                u_i * proj_i[2] - proj_i[0],
                v_i * proj_i[2] - proj_i[1],
                u_j * proj_j[2] - proj_j[0],
                v_j * proj_j[2] - proj_j[1],
            ],
            dim=0,
        )
        _, _, vh = torch.linalg.svd(system)
        xyz_h = vh[-1]
        denom = xyz_h[3]
        if torch.abs(denom) < 1e-8:
            denom = torch.sign(denom).clamp(min=0).mul(2).sub(1) * 1e-8
        xyz_h = xyz_h / denom
        xyz_h_list.append(xyz_h)

    xyz_h = torch.stack(xyz_h_list, dim=0)
    xyz_world = xyz_h[:, :3]

    uv_i_reproj, z_i, valid_i = project_points(xyz_world, intr_i, extr_i)
    uv_j_reproj, z_j, valid_j = project_points(xyz_world, intr_j, extr_j)
    err_i = torch.linalg.norm(uv_i_reproj - pts_i, dim=-1)
    err_j = torch.linalg.norm(uv_j_reproj - pts_j, dim=-1)
    reproj_error = 0.5 * (err_i + err_j)
    valid = (
        valid_i
        & valid_j
        & (z_i > min_depth)
        & (z_j > min_depth)
        & (err_i < max_reproj_error)
        & (err_j < max_reproj_error)
    )

    return {
        "xyz_world": xyz_world[valid],
        "uv_i": pts_i[valid],
        "z_i": z_i[valid],
        "uv_j": pts_j[valid],
        "z_j": z_j[valid],
        "valid": valid,
        "reproj_error": reproj_error,
    }
