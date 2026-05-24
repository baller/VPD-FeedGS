"""
DA3 batch 推理 + SAPD 锚点匹配校准 → 深度与点云导出。

从训练集随机取 1 组 stereo 样本：
  1. 左右图 batch 维拼接，单次 DA3 得相对深度 → da3/ 下 PLY + 深度
  2. Open3D Colored ICP（Park ICCV 2017）将右视点云配准到左视 →
     da3/merged_before_registration.ply、da3/merged_after_registration.ply
  3. SuperPoint+LightGlue 匹配 + 三角化锚点 + 仿射标定 → sapd/ 下 PLY + 深度
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

depth_anything_3 = pytest.importorskip(
    "depth_anything_3",
    reason="需要 depth_anything_3（将 Depth-Anything-3/src 加入 PYTHONPATH）",
)

from data.datasets import build_pag_dataset
from pag_splat_0307.model import depth_to_pointcloud, resolve_da3_checkpoint
from pag_splat_0307.prior_extractor import MonoPriorExtractor
from saw_splat.sapd.pipeline import SAPDPipeline
from saw_splat.config import load_config


DEFAULT_DA3_CHECKPOINT_SMALL = (
    "/data/sifang/.cache/huggingface/hub/models--depth-anything--DA3-SMALL/"
    "snapshots/e08cab65ca0ec38e7826075418411ab90cab4da3"
)
DEFAULT_DA3_CHECKPOINT_LARGE = "depth-anything/DA3-LARGE"


def _da3_available(da3_checkpoint: str | None = None) -> bool:
    ckpt = resolve_da3_checkpoint(
        da3_checkpoint
        or load_config(ROOT / "config" / "saw_splat.yaml").pagsplat.da3_checkpoint
    )
    return ckpt is None or Path(ckpt).exists()


def _train_data_available() -> bool:
    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    roots = getattr(cfg.dataset, "multi_train_roots", None) or [cfg.dataset.train_data_root]
    return any(Path(r).exists() for r in roots)


def _save_point_cloud_ply(
    path: Path,
    xyz: torch.Tensor,
    rgb: torch.Tensor,
) -> None:
    """xyz/rgb: (1, N, 3)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz_cpu = xyz[0].detach().float().cpu()
    rgb_cpu = (rgb[0].detach().float().cpu().clamp(0.0, 1.0) * 255).round().to(torch.uint8)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {xyz_cpu.shape[0]}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(xyz_cpu.tolist(), rgb_cpu.tolist()):
            handle.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def _img_to_rgb_flat(img: torch.Tensor) -> torch.Tensor:
    """(1, 3, H, W) in [-1,1] → (1, H*W, 3) in [0,1]"""
    rgb = (img * 0.5 + 0.5).clamp(0.0, 1.0)
    return rgb.permute(0, 2, 3, 1).reshape(1, -1, 3)


def _depth_to_colormap(depth: torch.Tensor, label: str = "") -> np.ndarray:
    array = depth.squeeze().detach().float().cpu().numpy()
    d_min, d_max = float(array.min()), float(array.max())
    if d_max > d_min:
        norm = ((array - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(array, dtype=np.uint8)
    image = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    if label:
        _put_text(image, f"{label} [{d_min:.3f}, {d_max:.3f}]")
    return image


def _img_tensor_to_bgr(img: torch.Tensor) -> np.ndarray:
    """(1,3,H,W) in [-1,1] → BGR uint8 for cv2."""
    rgb = (img[0].detach().float().cpu() * 0.5 + 0.5).clamp(0.0, 1.0)
    rgb = (rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _put_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int] = (8, 24),
    scale: float = 0.55,
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    if image.shape[0] == target_h:
        return image
    target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def _concat_horizontal(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    target_h = max(img.shape[0] for img in images)
    resized = [_resize_to_height(img, target_h) for img in images]
    if gap > 0:
        spacer = np.full((target_h, gap, 3), 255, dtype=np.uint8)
        parts: list[np.ndarray] = []
        for idx, img in enumerate(resized):
            if idx > 0:
                parts.append(spacer)
            parts.append(img)
        return np.concatenate(parts, axis=1)
    return np.concatenate(resized, axis=1)


def _concat_vertical(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    target_w = max(img.shape[1] for img in images)
    resized = []
    for img in images:
        if img.shape[1] != target_w:
            new_h = max(1, int(img.shape[0] * target_w / img.shape[1]))
            img = cv2.resize(img, (target_w, new_h), interpolation=cv2.INTER_LINEAR)
        resized.append(img)
    if gap > 0:
        spacer = np.full((gap, target_w, 3), 255, dtype=np.uint8)
        parts: list[np.ndarray] = []
        for idx, img in enumerate(resized):
            if idx > 0:
                parts.append(spacer)
            parts.append(img)
        return np.concatenate(parts, axis=0)
    return np.concatenate(resized, axis=0)


def _save_depth_artifacts(stem: Path, depth: torch.Tensor) -> None:
    """保存 (1,1,H,W) 深度：.pt + 可视化 .png"""
    stem.parent.mkdir(parents=True, exist_ok=True)
    torch.save(depth.detach().cpu(), f"{stem}.pt")
    cv2.imwrite(f"{stem}.png", _depth_to_colormap(depth)[:, :, ::-1])


def _depth_range(depth: torch.Tensor) -> list[float]:
    return [float(depth.min().cpu()), float(depth.max().cpu())]


def _load_sapd_pipeline(cfg, device: torch.device) -> SAPDPipeline:
    sapd_cfg = cfg.sapd
    return SAPDPipeline(
        min_matches=sapd_cfg.min_matches,
        min_inliers=sapd_cfg.min_inliers,
        min_inlier_ratio=sapd_cfg.min_inlier_ratio,
        ransac_iters=sapd_cfg.ransac_iters,
        affine_space=sapd_cfg.affine_space,
        inlier_thresh=sapd_cfg.inlier_thresh,
        max_keypoints=getattr(sapd_cfg, "max_keypoints", 2048),
        match_resize=getattr(sapd_cfg, "match_resize", 1024),
        superpoint_detection_threshold=getattr(
            sapd_cfg, "superpoint_detection_threshold", 0.0005
        ),
        superpoint_nms_radius=getattr(sapd_cfg, "superpoint_nms_radius", 4),
        lightglue_filter_threshold=getattr(sapd_cfg, "lightglue_filter_threshold", 0.1),
        lightglue_depth_confidence=getattr(sapd_cfg, "lightglue_depth_confidence", 0.95),
        lightglue_width_confidence=getattr(sapd_cfg, "lightglue_width_confidence", 0.99),
        device=device,
    )


def _sapd_summary(sapd: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "source_l",
        "source_r",
        "match_backend",
        "keypoint_count_l",
        "keypoint_count_r",
        "match_count",
        "valid_tri_count",
        "mean_inlier_ratio",
        "match_ms",
        "triangulation_ms",
        "calibration_ms",
        "total_ms",
        "lightglue_stop",
    ]
    summary = {key: sapd[key] for key in keys if key in sapd}
    for side in ("l", "r"):
        fit = sapd.get(f"fit_{side}")
        if isinstance(fit, dict):
            summary[f"fit_{side}"] = {
                "success": bool(fit.get("success", False)),
                "num_inliers": int(fit.get("num_inliers", 0)),
                "inlier_ratio": float(fit.get("inlier_ratio", 0.0)),
                "a": float(fit["a"].detach().cpu()) if isinstance(fit.get("a"), torch.Tensor) else fit.get("a"),
                "b": float(fit["b"].detach().cpu()) if isinstance(fit.get("b"), torch.Tensor) else fit.get("b"),
            }
    return summary


def _require_open3d():
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("需要 open3d，请执行: pip install open3d") from exc
    return o3d


def _o3d_registration_api(o3d):
    """Open3D 0.9 ``o3d.registration`` 与 0.13+ ``pipelines.registration`` 兼容。"""
    if hasattr(o3d, "pipelines") and hasattr(o3d.pipelines, "registration"):
        return o3d.pipelines.registration
    return o3d.registration


def _subsample_xyz_rgb(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    max_points: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(xyz.shape[1])
    if n <= max_points:
        return xyz, rgb
    rng = torch.Generator(device=xyz.device)
    rng.manual_seed(seed)
    idx = torch.randperm(n, generator=rng, device=xyz.device)[:max_points]
    return xyz[:, idx], rgb[:, idx]


def _torch_xyz_rgb_to_o3d(
    o3d,
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    *,
    max_points: int = 120_000,
    seed: int = 0,
) -> "o3d.geometry.PointCloud":
    xyz_s, rgb_s = _subsample_xyz_rgb(xyz, rgb, max_points, seed)
    pts = xyz_s[0].detach().float().cpu().numpy()
    cols = rgb_s[0].detach().float().cpu().clamp(0.0, 1.0).numpy()
    valid = np.isfinite(pts).all(axis=1)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts[valid])
    pcd.colors = o3d.utility.Vector3dVector(cols[valid])
    return pcd


def _scene_extent_scale(pcd) -> float:
    bbox = pcd.get_axis_aligned_bounding_box()
    extent = np.asarray(bbox.get_extent(), dtype=np.float64)
    return float(max(np.linalg.norm(extent), 1e-3))


def _estimate_normals_hybrid(o3d, pcd, radius: float) -> None:
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=max(radius * 2.0, 1e-4), max_nn=30)
    )


def _colored_pointcloud_registration(
    source_pcd,
    target_pcd,
    *,
    scene_scale: float | None = None,
    voxel_radii: tuple[float, float, float] | None = None,
    max_iters: tuple[int, int, int] = (50, 30, 14),
    use_point_to_plane_init: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Open3D Colored ICP（多尺度体素下采样 + 彩色 ICP）。

    参考: https://www.open3d.org/docs/0.9.0/tutorial/Advanced/colored_pointcloud_registration.html
    source 配准到 target 坐标系，返回 4x4 变换矩阵 T（source' = T @ source）。
    """
    o3d = _require_open3d()
    reg = _o3d_registration_api(o3d)
    ref_scale = scene_scale or max(_scene_extent_scale(source_pcd), _scene_extent_scale(target_pcd))
    unit = ref_scale / 2.0
    if voxel_radii is None:
        voxel_radii = (0.04 * unit, 0.02 * unit, 0.01 * unit)
    p2plane_dist = 0.02 * unit

    transform = np.eye(4, dtype=np.float64)
    init_fitness = 0.0
    init_rmse = 0.0
    if use_point_to_plane_init:
        src_init = source_pcd
        tgt_init = target_pcd
        _estimate_normals_hybrid(o3d, src_init, voxel_radii[0])
        _estimate_normals_hybrid(o3d, tgt_init, voxel_radii[0])
        init_result = reg.registration_icp(
            src_init,
            tgt_init,
            p2plane_dist,
            transform,
            reg.TransformationEstimationPointToPlane(),
        )
        transform = np.asarray(init_result.transformation, dtype=np.float64)
        init_fitness = float(init_result.fitness)
        init_rmse = float(init_result.inlier_rmse)

    scale_results: list[dict[str, float]] = []
    for radius, n_iter in zip(voxel_radii, max_iters):
        source_down = source_pcd.voxel_down_sample(float(radius))
        target_down = target_pcd.voxel_down_sample(float(radius))
        _estimate_normals_hybrid(o3d, source_down, radius)
        _estimate_normals_hybrid(o3d, target_down, radius)
        result = reg.registration_colored_icp(
            source_down,
            target_down,
            float(radius),
            transform,
            reg.TransformationEstimationForColoredICP(),
            reg.ICPConvergenceCriteria(
                relative_fitness=1e-6,
                relative_rmse=1e-6,
                max_iteration=int(n_iter),
            ),
        )
        transform = np.asarray(result.transformation, dtype=np.float64)
        scale_results.append(
            {
                "voxel_radius": float(radius),
                "max_iteration": int(n_iter),
                "fitness": float(result.fitness),
                "inlier_rmse": float(result.inlier_rmse),
            }
        )

    meta = {
        "scene_extent_scale": ref_scale,
        "voxel_radii": [float(v) for v in voxel_radii],
        "point_to_plane_init": {
            "enabled": use_point_to_plane_init,
            "max_correspondence_distance": float(p2plane_dist),
            "fitness": init_fitness,
            "inlier_rmse": init_rmse,
        },
        "colored_icp_scales": scale_results,
        "final_fitness": scale_results[-1]["fitness"] if scale_results else init_fitness,
        "final_inlier_rmse": scale_results[-1]["inlier_rmse"] if scale_results else init_rmse,
    }
    return transform, meta


def _apply_rigid_transform_xyz(xyz: torch.Tensor, transform: np.ndarray) -> torch.Tensor:
    """(1, N, 3) homogeneous rigid transform."""
    pts = xyz[0].detach().float()
    ones = torch.ones(pts.shape[0], 1, device=pts.device, dtype=pts.dtype)
    homo = torch.cat([pts, ones], dim=1)
    t = torch.as_tensor(transform, device=pts.device, dtype=pts.dtype)
    out = (homo @ t.T)[:, :3]
    return out.unsqueeze(0)


def _export_colored_icp_registered_merges(
    sub_dir: Path,
    xyz_l: torch.Tensor,
    xyz_r: torch.Tensor,
    rgb_l: torch.Tensor,
    rgb_r: torch.Tensor,
    *,
    max_points_per_view: int = 120_000,
) -> dict[str, Any]:
    """
    导出 DA3 左右点云 Colored ICP 配准前后的合并 PLY。

    - merged_before_registration.ply：右视未配准，直接 concat
    - merged_after_registration.ply：右视经 T 变换后与左视合并
    - right_registered.ply：仅配准后的右视
    """
    sub_dir.mkdir(parents=True, exist_ok=True)
    xyz_merged_before = torch.cat([xyz_l, xyz_r], dim=1)
    rgb_merged_before = torch.cat([rgb_l, rgb_r], dim=1)
    _save_point_cloud_ply(sub_dir / "merged_before_registration.ply", xyz_merged_before, rgb_merged_before)
    _save_point_cloud_ply(sub_dir / "merged.ply", xyz_merged_before, rgb_merged_before)

    o3d = _require_open3d()
    source = _torch_xyz_rgb_to_o3d(o3d, xyz_r, rgb_r, max_points=max_points_per_view, seed=1)
    target = _torch_xyz_rgb_to_o3d(o3d, xyz_l, rgb_l, max_points=max_points_per_view, seed=0)
    transform, reg_meta = _colored_pointcloud_registration(source, target)

    xyz_r_reg = _apply_rigid_transform_xyz(xyz_r, transform)
    rgb_r_reg = rgb_r
    _save_point_cloud_ply(sub_dir / "right_registered.ply", xyz_r_reg, rgb_r_reg)

    xyz_merged_after = torch.cat([xyz_l, xyz_r_reg], dim=1)
    rgb_merged_after = torch.cat([rgb_l, rgb_r_reg], dim=1)
    _save_point_cloud_ply(sub_dir / "merged_after_registration.ply", xyz_merged_after, rgb_merged_after)

    reg_meta["transform_4x4"] = transform.tolist()
    reg_meta["registration"] = "open3d_colored_icp"
    reg_meta["source_view"] = "right"
    reg_meta["target_view"] = "left"
    (sub_dir / "registration_colored_icp.json").write_text(
        json.dumps(reg_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "files": [
            "merged_before_registration.ply",
            "merged_after_registration.ply",
            "right_registered.ply",
            "registration_colored_icp.json",
        ],
        **reg_meta,
    }


def _export_stereo_depth_pointclouds(
    tag: str,
    depth_l: torch.Tensor,
    depth_r: torch.Tensor,
    lm: dict,
    rm: dict,
    out_dir: Path,
) -> dict[str, Any]:
    """导出单侧 stereo 深度 + 左/右/合并 PLY，返回统计信息。"""
    sub = out_dir / tag
    sub.mkdir(parents=True, exist_ok=True)

    xyz_l = depth_to_pointcloud(depth_l, lm["intr"], lm["extr"])
    xyz_r = depth_to_pointcloud(depth_r, rm["intr"], rm["extr"])
    xyz_merged = torch.cat([xyz_l, xyz_r], dim=1)

    rgb_l = _img_to_rgb_flat(lm["img"])
    rgb_r = _img_to_rgb_flat(rm["img"])
    rgb_merged = torch.cat([rgb_l, rgb_r], dim=1)

    _save_point_cloud_ply(sub / "left.ply", xyz_l, rgb_l)
    _save_point_cloud_ply(sub / "right.ply", xyz_r, rgb_r)
    _save_point_cloud_ply(sub / "merged.ply", xyz_merged, rgb_merged)
    _save_depth_artifacts(sub / "depth_l", depth_l)
    _save_depth_artifacts(sub / "depth_r", depth_r)

    stats: dict[str, Any] = {
        "subdir": tag,
        "num_points_l": int(xyz_l.shape[1]),
        "num_points_r": int(xyz_r.shape[1]),
        "depth_l_range": _depth_range(depth_l),
        "depth_r_range": _depth_range(depth_r),
        "files": [
            "left.ply",
            "right.ply",
            "merged.ply",
            "depth_l.pt",
            "depth_l.png",
            "depth_r.pt",
            "depth_r.png",
        ],
    }
    if tag == "da3":
        try:
            icp_stats = _export_colored_icp_registered_merges(sub, xyz_l, xyz_r, rgb_l, rgb_r)
            stats["colored_icp"] = icp_stats
            stats["files"].extend(icp_stats["files"])
        except RuntimeError as exc:
            stats["colored_icp"] = {"error": str(exc)}
    return stats


def _subsample_xyz(xyz: torch.Tensor, max_points: int, seed: int = 0) -> np.ndarray:
    pts = xyz[0].detach().float().cpu().numpy()
    if pts.shape[0] <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(pts.shape[0], size=max_points, replace=False)
    return pts[idx]


def _scatter_bev_compare(
    xyz_da3_l: torch.Tensor,
    xyz_da3_r: torch.Tensor,
    xyz_sapd_l: torch.Tensor,
    xyz_sapd_r: torch.Tensor,
    canvas: int = 720,
) -> np.ndarray:
    """俯视图 (X,Z)：蓝=DA3左 青=DA3右 绿=SAPD左 黄=SAPD右，直观看 merge 错位/对齐。"""
    panels = []
    for title, left, right, colors in [
        ("DA3 merge (misaligned)", xyz_da3_l, xyz_da3_r, ((255, 120, 80), (80, 180, 255))),
        ("SAPD merge (aligned)", xyz_sapd_l, xyz_sapd_r, ((80, 220, 120), (80, 255, 255))),
    ]:
        img = np.full((canvas, canvas, 3), 20, dtype=np.uint8)
        pts_l = _subsample_xyz(left, 6000, seed=1)
        pts_r = _subsample_xyz(right, 6000, seed=2)
        all_pts = np.concatenate([pts_l, pts_r], axis=0)
        xs = all_pts[:, 0]
        zs = all_pts[:, 2]
        x_min, x_max = float(xs.min()), float(xs.max())
        z_min, z_max = float(zs.min()), float(zs.max())
        pad = 0.05 * max(x_max - x_min, z_max - z_min, 1e-3)

        def to_px(x: float, z: float) -> tuple[int, int]:
            u = int((x - x_min + pad) / (x_max - x_min + 2 * pad) * (canvas - 1))
            v = int((1.0 - (z - z_min + pad) / (z_max - z_min + 2 * pad)) * (canvas - 1))
            return np.clip(u, 0, canvas - 1), np.clip(v, 0, canvas - 1)

        for pt, color in zip(pts_l, [colors[0]] * len(pts_l)):
            cv2.circle(img, to_px(float(pt[0]), float(pt[2])), 1, color, -1, cv2.LINE_AA)
        for pt, color in zip(pts_r, [colors[1]] * len(pts_r)):
            cv2.circle(img, to_px(float(pt[0]), float(pt[2])), 1, color, -1, cv2.LINE_AA)
        _put_text(img, title, (8, 24))
        _put_text(img, "X ->  |  Z v (top-down)", (8, 48), scale=0.45)
        panels.append(img)
    return _concat_horizontal(panels, gap=12)


def _draw_stereo_matches(
    img_l: np.ndarray,
    img_r: np.ndarray,
    pts_l: np.ndarray,
    pts_r: np.ndarray,
    inlier_mask: np.ndarray | None = None,
    max_draw: int = 250,
) -> np.ndarray:
    canvas = np.concatenate([img_l, img_r], axis=1)
    offset = np.array([img_l.shape[1], 0], dtype=np.float32)
    n = min(len(pts_l), len(pts_r), max_draw)
    if n == 0:
        _put_text(canvas, "no matches")
        return canvas
    for i in range(n):
        inl = True if inlier_mask is None else bool(inlier_mask[i])
        color = (72, 200, 48) if inl else (60, 70, 220)  # BGR
        p_l = tuple(np.round(pts_l[i]).astype(int))
        p_r = tuple(np.round(pts_r[i] + offset).astype(int))
        cv2.circle(canvas, p_l, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p_r, 3, color, -1, cv2.LINE_AA)
        cv2.line(canvas, p_l, p_r, color, 1, cv2.LINE_AA)
    _put_text(canvas, "① SuperPoint+LightGlue matches (green=inlier, red=outlier)", (8, 24))
    return canvas


def _overlay_anchor_depth(
    image: np.ndarray,
    uv: np.ndarray,
    z_metric: np.ndarray,
    inlier_mask: np.ndarray,
    title: str,
) -> np.ndarray:
    out = image.copy()
    for pt, z_val, inl in zip(uv, z_metric, inlier_mask):
        color = (72, 200, 48) if bool(inl) else (60, 70, 220)
        center = tuple(np.round(pt).astype(int))
        cv2.circle(out, center, 5, color, -1, cv2.LINE_AA)
        if bool(inl):
            cv2.putText(
                out,
                f"{float(z_val):.2f}m",
                (center[0] + 6, center[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
                cv2.LINE_AA,
            )
    _put_text(out, title, (8, 24))
    return out


def _affine_scatter_plot(
    d_rel: torch.Tensor,
    uv: np.ndarray,
    z_anchor: np.ndarray,
    inlier_mask: np.ndarray,
    fit: dict,
    side: str,
    size: int = 480,
) -> np.ndarray:
    """逆深度仿射标定：横轴 d_rel(锚点采样)，纵轴 1/z_metric。"""
    from saw_splat.sapd.affine_calibration import sample_depth_at_uv

    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    device = d_rel.device
    uv_t = torch.as_tensor(uv, device=device, dtype=d_rel.dtype)
    z_t = torch.as_tensor(z_anchor, device=device, dtype=d_rel.dtype)
    x = sample_depth_at_uv(d_rel, uv_t).detach().cpu().numpy()
    y = 1.0 / np.clip(z_anchor, 1e-6, None)

    x_inl = x[inlier_mask]
    y_inl = y[inlier_mask]
    x_out = x[~inlier_mask]
    y_out = y[~inlier_mask]

    def norm_to_px(xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
        x_min, x_max = float(xv.min()), float(xv.max())
        y_min, y_max = float(yv.min()), float(yv.max())
        x_pad = 0.1 * max(x_max - x_min, 1e-6)
        y_pad = 0.1 * max(y_max - y_min, 1e-6)
        px = ((xv - x_min + x_pad) / (x_max - x_min + 2 * x_pad) * (size - 40) + 20).astype(int)
        py = ((1.0 - (yv - y_min + y_pad) / (y_max - y_min + 2 * y_pad)) * (size - 40) + 20).astype(int)
        return np.stack([px, py], axis=1)

    if len(x):
        all_px = norm_to_px(x, y)
        if len(x_out):
            for p in all_px[~inlier_mask]:
                cv2.circle(canvas, tuple(p), 4, (60, 70, 220), -1, cv2.LINE_AA)
        if len(x_inl):
            for p in all_px[inlier_mask]:
                cv2.circle(canvas, tuple(p), 4, (72, 200, 48), -1, cv2.LINE_AA)

        a = float(fit.get("a", 1.0))
        b = float(fit.get("b", 0.0))
        x_line = np.linspace(float(x.min()), float(x.max()), 64)
        y_line = a * x_line + b
        line_px = norm_to_px(x_line, y_line)
        for i in range(len(line_px) - 1):
            cv2.line(canvas, tuple(line_px[i]), tuple(line_px[i + 1]), (255, 160, 40), 2, cv2.LINE_AA)
    else:
        a = float(fit.get("a", 1.0))
        b = float(fit.get("b", 0.0))

    _put_text(canvas, f"③ Affine fit ({side}): 1/z = a*d_rel + b", (8, 24), scale=0.48)
    _put_text(canvas, f"a={a:.4f} b={b:.4f} inliers={int(fit.get('num_inliers', 0))}", (8, 48), scale=0.45)
    _put_text(canvas, "x: DA3 d_rel @ anchor", (8, size - 12), scale=0.42)
    return canvas


def _export_sapd_process_visualizations(
    out_dir: Path,
    lm: dict,
    rm: dict,
    depth_da3_l: torch.Tensor,
    depth_da3_r: torch.Tensor,
    depth_sapd_l: torch.Tensor,
    depth_sapd_r: torch.Tensor,
    sapd_out: dict[str, Any],
    match_result: dict[str, Any],
    sample_name: str,
) -> list[str]:
    vis_dir = out_dir / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    img_l = _img_tensor_to_bgr(lm["img"])
    img_r = _img_tensor_to_bgr(rm["img"])
    tri = sapd_out["triangulation"]
    fit_l = sapd_out["fit_l"]
    fit_r = sapd_out["fit_r"]

    uv_l = tri["uv_i"].detach().cpu().numpy()
    uv_r = tri["uv_j"].detach().cpu().numpy()
    z_l = tri["z_i"].detach().cpu().numpy()
    z_r = tri["z_j"].detach().cpu().numpy()
    inlier_l = fit_l["inlier_mask"].detach().cpu().numpy().astype(bool)
    inlier_r = fit_r["inlier_mask"].detach().cpu().numpy().astype(bool)

    pts_match_l = np.asarray(match_result["pts_i"], dtype=np.float32)
    pts_match_r = np.asarray(match_result["pts_j"], dtype=np.float32)

    # ① 匹配连线（全匹配）
    match_vis = _draw_stereo_matches(img_l, img_r, pts_match_l, pts_match_r, inlier_mask=None)
    cv2.imwrite(str(vis_dir / "01_match_all.jpg"), match_vis)

    # ② 三角化锚点 + RANSAC inlier（子集）
    match_tri_vis = _draw_stereo_matches(img_l, img_r, uv_l, uv_r, inlier_mask=inlier_l)
    _put_text(match_tri_vis, f"valid_tri={int(tri['valid'].sum())} (after reproj filter)", (8, 48), scale=0.45)
    cv2.imwrite(str(vis_dir / "02_match_tri_inliers.jpg"), match_tri_vis)

    anchor_l = _overlay_anchor_depth(
        img_l,
        uv_l,
        z_l,
        inlier_l,
        "② Left anchors: metric z (green=inlier)",
    )
    anchor_r = _overlay_anchor_depth(
        img_r,
        uv_r,
        z_r,
        inlier_r,
        "② Right anchors: metric z (green=inlier)",
    )
    cv2.imwrite(str(vis_dir / "03_anchors_left.jpg"), anchor_l)
    cv2.imwrite(str(vis_dir / "03_anchors_right.jpg"), anchor_r)

    # ③ 仿射标定散点
    cv2.imwrite(
        str(vis_dir / "04_affine_fit_left.jpg"),
        _affine_scatter_plot(depth_da3_l, uv_l, z_l, inlier_l, fit_l, "left"),
    )
    cv2.imwrite(
        str(vis_dir / "04_affine_fit_right.jpg"),
        _affine_scatter_plot(depth_da3_r, uv_r, z_r, inlier_r, fit_r, "right"),
    )

    # ④ 深度对比 DA3 vs SAPD
    depth_row = _concat_horizontal(
        [
            _depth_to_colormap(depth_da3_l, "DA3 L (relative)"),
            _depth_to_colormap(depth_da3_r, "DA3 R (relative)"),
            _depth_to_colormap(depth_sapd_l, "SAPD L (metric)"),
            _depth_to_colormap(depth_sapd_r, "SAPD R (metric)"),
        ],
        gap=6,
    )
    cv2.imwrite(str(vis_dir / "05_depth_da3_vs_sapd.jpg"), depth_row)

    diff_l = (depth_sapd_l - depth_da3_l).abs()
    diff_r = (depth_sapd_r - depth_da3_r).abs()
    ratio_l = depth_sapd_l / depth_da3_l.clamp_min(1e-6)
    ratio_r = depth_sapd_r / depth_da3_r.clamp_min(1e-6)
    diff_row = _concat_horizontal(
        [
            _depth_to_colormap(diff_l, "|SAPD-DA3| L"),
            _depth_to_colormap(diff_r, "|SAPD-DA3| R"),
            _depth_to_colormap(ratio_l, "SAPD/DA3 L"),
            _depth_to_colormap(ratio_r, "SAPD/DA3 R"),
        ],
        gap=6,
    )
    cv2.imwrite(str(vis_dir / "06_depth_delta_ratio.jpg"), diff_row)

    # ⑤ merge 俯视图：直观看错位 vs 对齐
    xyz_da3_l = depth_to_pointcloud(depth_da3_l, lm["intr"], lm["extr"])
    xyz_da3_r = depth_to_pointcloud(depth_da3_r, rm["intr"], rm["extr"])
    xyz_sapd_l = depth_to_pointcloud(depth_sapd_l, lm["intr"], lm["extr"])
    xyz_sapd_r = depth_to_pointcloud(depth_sapd_r, rm["intr"], rm["extr"])
    bev = _scatter_bev_compare(xyz_da3_l, xyz_da3_r, xyz_sapd_l, xyz_sapd_r)
    cv2.imwrite(str(vis_dir / "07_merge_bev_compare.jpg"), bev)

    # 流程说明条
    header_h = 56
    header_w = max(match_vis.shape[1], depth_row.shape[1], bev.shape[1])
    header = np.full((header_h, header_w, 3), 245, dtype=np.uint8)
    lines = [
        f"SAPD pipeline @ {sample_name}",
        (
            f"match={sapd_out['match_count']} tri={sapd_out['valid_tri_count']} "
            f"inlier_ratio={sapd_out['mean_inlier_ratio']:.3f} "
            f"| inv_depth: 1/z = a*d_rel+b"
        ),
    ]
    for i, line in enumerate(lines):
        _put_text(header, line, (8, 22 + i * 22), scale=0.5 if i else 0.58)

    overview = _concat_vertical(
        [
            header,
            match_tri_vis,
            _concat_horizontal([anchor_l, anchor_r], gap=8),
            _concat_horizontal(
                [
                    _affine_scatter_plot(depth_da3_l, uv_l, z_l, inlier_l, fit_l, "left"),
                    _affine_scatter_plot(depth_da3_r, uv_r, z_r, inlier_r, fit_r, "right"),
                ],
                gap=8,
            ),
            depth_row,
            bev,
        ],
        gap=10,
    )
    cv2.imwrite(str(vis_dir / "00_overview.jpg"), overview)

    readme = """# SAPD 可视化说明

| 文件 | 含义 |
|------|------|
| 00_overview.jpg | 全流程拼图（推荐先看） |
| 01_match_all.jpg | ① LightGlue 全部匹配连线 |
| 02_match_tri_inliers.jpg | ② 三角化后锚点 + RANSAC inlier（绿/红） |
| 03_anchors_*.jpg | 锚点处 metric 深度 z（米） |
| 04_affine_fit_*.jpg | ③ 逆深度仿射：d_rel → 1/z，黄线=拟合 |
| 05_depth_da3_vs_sapd.jpg | DA3 相对深度 vs SAPD 标定后深度 |
| 06_depth_delta_ratio.jpg | 深度差与比值图 |
| 07_merge_bev_compare.jpg | ⑤ 俯视图：DA3 merge 错位 vs SAPD 对齐 |

流程：DA3 batch → 匹配 → 三角化 metric 锚点 → 每视图 RANSAC 仿射 → d_pseudo → 点云
"""
    (vis_dir / "README.md").write_text(readme, encoding="utf-8")

    saved = sorted(p.name for p in vis_dir.iterdir() if p.suffix in {".jpg", ".md"})
    return saved


@torch.no_grad()
def predict_depth_batched_stereo(
    prior_extractor: MonoPriorExtractor,
    img_l: torch.Tensor,
    img_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    左右视图在 batch 维拼接，单次 DA3 前向。

    Args:
        img_l, img_r: 各 (1, 3, H, W)，已归一化到 [-1, 1]

    Returns:
        depth_l, depth_r: 各 (1, 1, H, W) 相对深度
    """
    imgs = torch.cat([img_l, img_r], dim=0)
    d_rel, _ = prior_extractor._forward_da3(imgs)
    depth_l = d_rel[0:1].unsqueeze(1)
    depth_r = d_rel[1:2].unsqueeze(1)
    return depth_l, depth_r


def _load_mono_prior_extractor(
    device: torch.device,
    da3_checkpoint: str | None = None,
) -> MonoPriorExtractor:
    from depth_anything_3.api import DepthAnything3

    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    ckpt = resolve_da3_checkpoint(da3_checkpoint or cfg.pagsplat.da3_checkpoint)
    da3_api = DepthAnything3.from_pretrained(ckpt)
    da3_api = da3_api.to(device).eval()

    embed_dim = 768
    for name, param in da3_api.model.backbone.named_parameters():
        if "patch_embed" in name and "weight" in name and param.ndim == 4:
            embed_dim = int(param.shape[0])
            break

    return MonoPriorExtractor(
        da3_net=da3_api.model,
        embed_dim=embed_dim,
        feat_channels=cfg.pagsplat.feat_channels,
        feat_stride=cfg.pagsplat.feat_stride,
        feat_layer=cfg.pagsplat.feat_layer,
    ).to(device)


def _view_to_device(view: dict, device: torch.device) -> dict:
    out = {}
    for key, value in view.items():
        if isinstance(value, torch.Tensor):
            t = value.to(device)
            if key in ("img", "intr", "extr") and t.dim() in (2, 3):
                t = t.unsqueeze(0)
            out[key] = t
        else:
            out[key] = value
    return out


DEFAULT_ARTIFACT_ROOT = ROOT / "insights" / "artifacts" / "da3_batched_pointcloud"


def run_da3_batched_stereo_pointcloud_export(
    out_root: Path | None = None,
    *,
    seed: int = 42,
    index: int | None = None,
    da3_checkpoint: str | None = None,
) -> Path:
    """
    用 hias_gps_plus_data 训练集样本跑 DA3 batch 推理并导出 PLY。

    Returns:
        写入 left/right/merged.ply 的目录路径。
    """
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    ckpt_resolved = resolve_da3_checkpoint(da3_checkpoint or cfg.pagsplat.da3_checkpoint)
    if not _da3_available(da3_checkpoint):
        raise RuntimeError(f"DA3 checkpoint 不可用: {da3_checkpoint or cfg.pagsplat.da3_checkpoint}")
    if not _train_data_available():
        raise RuntimeError("训练数据路径不存在")

    device = torch.device("cuda")
    dataset = build_pag_dataset(cfg.dataset, phase="train")
    if len(dataset) == 0:
        raise RuntimeError("训练集为空")

    rng = random.Random(seed)
    pick = int(index) if index is not None else rng.randrange(len(dataset))
    sample = dataset[pick]

    prior = _load_mono_prior_extractor(device, da3_checkpoint=da3_checkpoint)
    prior.eval()

    lm = _view_to_device(sample["lmain"], device)
    rm = _view_to_device(sample["rmain"], device)

    depth_l, depth_r = predict_depth_batched_stereo(prior, lm["img"], rm["img"])

    sapd = _load_sapd_pipeline(cfg, device)
    match_result = sapd.matcher.match(lm["img"], rm["img"])
    sapd_out = sapd._run_sparse({"lmain": lm, "rmain": rm}, depth_l, depth_r, match_result)
    depth_sapd_l = sapd_out["d_pseudo_l"]
    depth_sapd_r = sapd_out["d_pseudo_r"]

    model_tag = "da3large" if da3_checkpoint and "LARGE" in str(da3_checkpoint).upper() else "da3small"
    tag = f"{sample['name']}_idx{pick}_{model_tag}"
    out_dir = (out_root or DEFAULT_ARTIFACT_ROOT) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for legacy in ("left.ply", "right.ply", "merged.ply"):
        legacy_path = out_dir / legacy
        if legacy_path.exists():
            legacy_path.unlink()

    da3_stats = _export_stereo_depth_pointclouds("da3", depth_l, depth_r, lm, rm, out_dir)
    sapd_stats = _export_stereo_depth_pointclouds(
        "sapd", depth_sapd_l, depth_sapd_r, lm, rm, out_dir
    )

    vis_files = _export_sapd_process_visualizations(
        out_dir,
        lm,
        rm,
        depth_l,
        depth_r,
        depth_sapd_l,
        depth_sapd_r,
        sapd_out,
        match_result,
        sample["name"],
    )

    meta = {
        "da3_checkpoint": str(ckpt_resolved or da3_checkpoint or cfg.pagsplat.da3_checkpoint),
        "da3_model_tag": model_tag,
        "sample_name": sample["name"],
        "dataset_index": pick,
        "cam_id_l": int(sample["cam_id_l"]),
        "cam_id_r": int(sample["cam_id_r"]),
        "cam_id_n": int(sample["cam_id_n"]),
        "image_hw": [int(lm["img"].shape[-2]), int(lm["img"].shape[-1])],
        "da3": da3_stats,
        "sapd": {**sapd_stats, "pipeline": _sapd_summary(sapd_out)},
        "visualizations": vis_files,
        "data_root": str(cfg.dataset.train_data_root),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[da3_batched_pointcloud] sample={sample['name']} index={pick}")
    print(f"[da3_batched_pointcloud] sapd matches={sapd_out['match_count']} "
          f"tri={sapd_out['valid_tri_count']} inlier_ratio={sapd_out['mean_inlier_ratio']:.4f}")
    print(f"[da3_batched_pointcloud] vis -> {out_dir / 'vis' / '00_overview.jpg'}")
    print(f"[da3_batched_pointcloud] output_dir={out_dir}")
    return out_dir


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
@pytest.mark.skipif(not _da3_available(), reason="DA3 checkpoint 不可用")
@pytest.mark.skipif(not _train_data_available(), reason="训练数据路径不存在")
def test_da3_batched_stereo_pointclouds_saved(tmp_path: Path) -> None:
    """DA3 batch 深度 + SAPD 锚点校准深度，各导出 PLY 与深度图。"""
    out_dir = run_da3_batched_stereo_pointcloud_export(tmp_path / "da3_batched_pointcloud")

    for tag in ("da3", "sapd"):
        sub = out_dir / tag
        assert (sub / "left.ply").exists()
        assert (sub / "right.ply").exists()
        assert (sub / "merged.ply").exists()
        assert (sub / "depth_l.pt").exists()
        assert (sub / "depth_r.pt").exists()
    da3_sub = out_dir / "da3"
    assert (da3_sub / "merged_before_registration.ply").exists()
    assert (da3_sub / "merged_after_registration.ply").exists()
    assert (da3_sub / "registration_colored_icp.json").exists()
    assert (out_dir / "meta.json").exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["sapd"]["pipeline"]["source_l"] == "sparse_anchor"
    vis = out_dir / "vis"
    assert (vis / "00_overview.jpg").exists()
    assert (vis / "07_merge_bev_compare.jpg").exists()


def test_colored_icp_recovers_known_rigid_shift(tmp_path: Path) -> None:
    """Colored ICP 应能恢复已知平移（不依赖 DA3/CUDA）。"""
    pytest.importorskip("open3d")
    o3d = _require_open3d()

    pts = np.random.default_rng(0).uniform(-0.5, 0.5, size=(2000, 3)).astype(np.float32)
    cols = np.random.default_rng(1).uniform(0.0, 1.0, size=(2000, 3)).astype(np.float32)
    shift = np.array([0.08, 0.0, 0.0], dtype=np.float32)

    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(pts)
    target.colors = o3d.utility.Vector3dVector(cols)

    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(pts + shift)
    source.colors = o3d.utility.Vector3dVector(cols)

    transform, meta = _colored_pointcloud_registration(
        source,
        target,
        scene_scale=1.0,
        voxel_radii=(0.04, 0.02, 0.01),
        max_iters=(20, 12, 8),
    )
    recovered_t = transform[:3, 3].astype(np.float32)
    assert meta["final_fitness"] > 0.3
    assert float(np.linalg.norm(recovered_t + shift)) < 0.03


def test_forward_da3_accepts_arbitrary_batch_size() -> None:
    """_forward_da3 对 B>1 的输出形状与 B=1 一致（不依赖真实权重）。"""
    class _FakeDa3Net(torch.nn.Module):
        PATCH = 14

        def forward(self, x, export_feat_layers=None):
            b, n, _, h, w = x.shape
            depth = torch.ones(b, n, h, w, device=x.device)
            layer = export_feat_layers[0] if export_feat_layers else 8
            hp, wp = h // self.PATCH, w // self.PATCH
            feat = torch.zeros(b, n, hp, wp, 4, device=x.device)
            return type("Out", (), {"depth": depth, "aux": {f"feat_layer_{layer}": feat}})()

    prior = MonoPriorExtractor(da3_net=_FakeDa3Net(), embed_dim=4, feat_channels=8, feat_stride=4)
    d1, _ = prior._forward_da3(torch.randn(1, 3, 56, 70))
    d3, _ = prior._forward_da3(torch.randn(3, 3, 56, 70))
    assert d1.shape == (1, 56, 70)
    assert d3.shape == (3, 56, 70)


def _collect_run_indices(
    args: argparse.Namespace,
    dataset_len: int,
    rng: random.Random,
) -> list[int | None]:
    """Resolve which dataset indices to export (may include None = one random pick)."""
    indices: list[int | None] = []
    if args.indices:
        for part in str(args.indices).split(","):
            part = part.strip()
            if part:
                indices.append(int(part))
    if args.index is not None:
        if args.index not in indices:
            indices.append(args.index)
    if args.num_random:
        pool = [i for i in range(dataset_len) if i not in indices]
        rng.shuffle(pool)
        for idx in pool[: args.num_random]:
            indices.append(idx)
    if not indices:
        indices.append(None)
    return indices


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DA3 batch 立体点云 + SAPD + Colored ICP 导出")
    parser.add_argument(
        "--da3-checkpoint",
        default=None,
        help=f"DA3 权重路径或 HF id（默认 saw_splat.yaml SMALL；可设 {DEFAULT_DA3_CHECKPOINT_LARGE}）",
    )
    parser.add_argument("--index", type=int, default=None, help="训练集样本下标（默认随机）")
    parser.add_argument(
        "--indices",
        default=None,
        help="逗号分隔的多个训练集下标，例如 512,2048,8192",
    )
    parser.add_argument(
        "--num-random",
        type=int,
        default=0,
        help="在已有下标之外再随机抽取 N 个训练样本（使用 --seed）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help=f"输出根目录（默认 {DEFAULT_ARTIFACT_ROOT}）",
    )
    return parser


if __name__ == "__main__":
    args = _build_cli().parse_args()
    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    dataset = build_pag_dataset(cfg.dataset, phase="train")
    rng = random.Random(args.seed)
    run_list = _collect_run_indices(args, len(dataset), rng)
    for pick in run_list:
        run_da3_batched_stereo_pointcloud_export(
            args.out_root,
            seed=args.seed,
            index=pick,
            da3_checkpoint=args.da3_checkpoint,
        )
