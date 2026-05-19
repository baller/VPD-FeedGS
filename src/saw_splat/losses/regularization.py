from __future__ import annotations

import torch


def bounded_delta_regularization(delta: torch.Tensor) -> torch.Tensor:
    return delta.abs().mean()


def _valid_uv_mask(
    uv: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    valid = torch.isfinite(uv).all(dim=-1)
    u = uv[..., 0].round().long()
    v = uv[..., 1].round().long()
    valid = valid & (u >= 0) & (u < int(width)) & (v >= 0) & (v < int(height))
    return valid


def _uv_to_flat_indices(
    uv: torch.Tensor,
    width: int,
) -> torch.Tensor:
    u = uv[..., 0].round().long()
    v = uv[..., 1].round().long()
    return (v * int(width) + u).long()


def anchor_chamfer_distance_loss(
    xyz1: torch.Tensor,
    xyz2: torch.Tensor,
    *,
    uv_l: torch.Tensor,
    uv_r: torch.Tensor,
    height: int,
    width: int,
    inlier_mask: torch.Tensor | None = None,
    chunk: int = 512,
) -> torch.Tensor:
    """Chamfer only on sparse corresponding anchor pixels."""
    losses = []
    if uv_l.dim() == 2:
        uv_l = uv_l.unsqueeze(0)
    if uv_r.dim() == 2:
        uv_r = uv_r.unsqueeze(0)
    if inlier_mask is not None and inlier_mask.dim() == 1:
        inlier_mask = inlier_mask.unsqueeze(0)

    for batch_idx in range(xyz1.shape[0]):
        left_uv = uv_l[min(batch_idx, uv_l.shape[0] - 1)]
        right_uv = uv_r[min(batch_idx, uv_r.shape[0] - 1)]
        count = min(left_uv.shape[0], right_uv.shape[0])
        if count < 2:
            continue
        left_uv = left_uv[:count]
        right_uv = right_uv[:count]
        if inlier_mask is not None:
            mask = inlier_mask[min(batch_idx, inlier_mask.shape[0] - 1)].bool()[:count]
            left_uv = left_uv[mask]
            right_uv = right_uv[mask]
            if left_uv.shape[0] < 2:
                continue

        left_uv = left_uv.to(device=xyz1.device, dtype=torch.float32)
        right_uv = right_uv.to(device=xyz2.device, dtype=torch.float32)
        pair_valid = _valid_uv_mask(left_uv, height, width) & _valid_uv_mask(right_uv, height, width)
        left_uv = left_uv[pair_valid]
        right_uv = right_uv[pair_valid]
        if left_uv.shape[0] < 2:
            continue
        idx_l = _uv_to_flat_indices(left_uv, width)
        idx_r = _uv_to_flat_indices(right_uv, width)
        pts1 = xyz1[batch_idx, idx_l]
        pts2 = xyz2[batch_idx, idx_r]

        finite = torch.isfinite(pts1).all(dim=-1) & torch.isfinite(pts2).all(dim=-1)
        pts1 = pts1[finite]
        pts2 = pts2[finite]
        if pts1.shape[0] < 2:
            continue

        min_sq_12 = []
        for i in range(0, pts1.shape[0], int(chunk)):
            sub = pts1[i:i + int(chunk)]
            d2 = ((sub.unsqueeze(1) - pts2.unsqueeze(0)) ** 2).sum(-1)
            min_sq_12.append(d2.min(dim=1).values)

        min_sq_21 = []
        for j in range(0, pts2.shape[0], int(chunk)):
            sub = pts2[j:j + int(chunk)]
            d2 = ((sub.unsqueeze(1) - pts1.unsqueeze(0)) ** 2).sum(-1)
            min_sq_21.append(d2.min(dim=1).values)

        cd_12 = torch.cat(min_sq_12, dim=0).mean()
        cd_21 = torch.cat(min_sq_21, dim=0).mean()
        losses.append((cd_12 + cd_21) * 0.5)

    if not losses:
        return xyz1.new_tensor(0.0)
    return torch.stack(losses).mean()


def chamfer_distance_loss(
    xyz1: torch.Tensor,
    xyz2: torch.Tensor,
    valid1: torch.Tensor | None = None,
    valid2: torch.Tensor | None = None,
    n_samples: int = 5000,
    chunk: int = 512,
) -> torch.Tensor:
    losses = []
    for batch_idx in range(xyz1.shape[0]):
        pts1 = xyz1[batch_idx]
        pts2 = xyz2[batch_idx]

        if valid1 is not None:
            pts1 = pts1[valid1[batch_idx].bool()]
        if valid2 is not None:
            pts2 = pts2[valid2[batch_idx].bool()]

        if pts1.shape[0] < 2 or pts2.shape[0] < 2:
            continue

        n1 = min(int(n_samples), pts1.shape[0])
        n2 = min(int(n_samples), pts2.shape[0])
        p1 = pts1[torch.randperm(pts1.shape[0], device=pts1.device)[:n1]].unsqueeze(0)
        p2 = pts2[torch.randperm(pts2.shape[0], device=pts2.device)[:n2]].unsqueeze(0)

        min_sq_12 = []
        for i in range(0, n1, int(chunk)):
            sub = p1[:, i:i + chunk]
            d2 = ((sub.unsqueeze(2) - p2.unsqueeze(1)) ** 2).sum(-1)
            min_sq_12.append(d2.min(dim=2).values)

        min_sq_21 = []
        for j in range(0, n2, int(chunk)):
            sub = p2[:, j:j + chunk]
            d2 = ((sub.unsqueeze(2) - p1.unsqueeze(1)) ** 2).sum(-1)
            min_sq_21.append(d2.min(dim=2).values)

        cd_12 = torch.cat(min_sq_12, dim=1).mean()
        cd_21 = torch.cat(min_sq_21, dim=1).mean()
        losses.append((cd_12 + cd_21) * 0.5)

    if not losses:
        return xyz1.new_tensor(0.0)
    return torch.stack(losses).mean()
