"""Shared inference helpers for test.py / run_interpolation.py."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from vpd_feedgs.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2


def expand_views_for_loop(views: list[int], loop: bool = False) -> list[int]:
    if not loop:
        return list(views)
    if len(views) == 2:
        return [views[0], views[1], views[0]]
    return list(views) + list(reversed(views[:-1]))


def interpolation_segment(
    frame_idx: int, total_frames: int, views: list[int]
) -> tuple[int, int, float]:
    if len(views) < 2:
        raise ValueError("at least two views are required")
    if total_frames <= 1:
        return int(views[0]), int(views[1]), 0.0
    path_pos = (frame_idx / max(total_frames - 1, 1)) * (len(views) - 1)
    start_idx = min(int(np.floor(path_pos)), len(views) - 2)
    end_idx = start_idx + 1
    local_t = float(path_pos - start_idx)
    return int(views[start_idx]), int(views[end_idx]), local_t


def cfg_get(config: Any, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def step_from_ckpt_path(path: str | None) -> int | None:
    if not path:
        return None
    match = re.search(r"iter(\d+)", Path(path).stem)
    return int(match.group(1)) if match else None


def build_sapd_pipeline_from_cfg(cfg, device: str | torch.device = "cuda"):
    from saw_splat.sapd.pipeline import SAPDPipeline

    method_cfg = cfg_get(cfg, "method", {})
    if not bool(cfg_get(method_cfg, "use_sapd", False)):
        return None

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


def bgl_delta_max_from_cfg(cfg) -> float:
    bgl_cfg = cfg_get(cfg, "bgl", {})
    schedule = cfg_get(bgl_cfg, "delta_schedule", None)
    step = step_from_ckpt_path(cfg_get(cfg, "restore_ckpt", None))
    if schedule is not None and step is not None:
        enable = int(cfg_get(schedule, "enable_step", 5000))
        end = int(cfg_get(schedule, "end_step", 15000))
        start_delta = float(cfg_get(schedule, "start_delta", 0.30))
        end_delta = float(cfg_get(schedule, "end_delta", 0.10))
        if step < enable:
            return 0.0
        if step >= end or end <= enable:
            return end_delta
        progress = (step - enable) / float(end - enable)
        return start_delta + progress * (end_delta - start_delta)
    return float(cfg_get(bgl_cfg, "delta_max", 0.10))


def apply_inference_schedules(model, cfg) -> None:
    """Match training-time module switches at the checkpoint step."""
    step = step_from_ckpt_path(cfg_get(cfg, "restore_ckpt", None)) or 0
    if hasattr(model, "set_wgs_runtime_enabled"):
        start = int(cfg_get(cfg_get(cfg, "wgs", {}), "start_step", 0))
        model.set_wgs_runtime_enabled(step >= start)
    if hasattr(model, "bgl_lifting") and hasattr(model.bgl_lifting, "set_delta_max"):
        model.bgl_lifting.set_delta_max(bgl_delta_max_from_cfg(cfg))


def _extr_to_pose_c2w(extr: np.ndarray) -> np.ndarray:
    pose_w2c = np.eye(4, dtype=np.float32)
    pose_w2c[:3, :4] = np.asarray(extr, dtype=np.float32).reshape(3, 4)
    return np.linalg.inv(pose_w2c)


def _pose_c2w_to_extr(pose_c2w: np.ndarray) -> np.ndarray:
    pose_w2c = np.linalg.inv(pose_c2w)
    return pose_w2c[:3, :4].astype(np.float32)


def blend_extr_intr_slerp(
    extr_a: np.ndarray,
    intr_a: np.ndarray,
    extr_b: np.ndarray,
    intr_b: np.ndarray,
    t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """SE(3) slerp on rotation + linear translation/intrinsics (GPS+ run_interpolation)."""
    t = float(np.clip(t, 0.0, 1.0))
    pose_a = _extr_to_pose_c2w(extr_a)
    pose_b = _extr_to_pose_c2w(extr_b)
    rots = Rot.from_matrix(np.stack([pose_a[:3, :3], pose_b[:3, :3]]))
    rot = Slerp([0.0, 1.0], rots)(t).as_matrix()
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = rot
    pose[:3, 3] = (1.0 - t) * pose_a[:3, 3] + t * pose_b[:3, 3]
    extr = _pose_c2w_to_extr(pose)
    intr = (1.0 - t) * intr_a + t * intr_b
    return extr, intr


def _legacy_stereo_json_path(data_root: str, sample_name: str) -> str:
    return os.path.join(data_root, "parameter", sample_name, "0_1.json")


def _load_legacy_stereo_json(data_root: str, sample_name: str) -> dict[str, np.ndarray]:
    json_path = _legacy_stereo_json_path(data_root, sample_name)
    with open(json_path, encoding="utf-8") as handle:
        raw = json.load(handle)
    return {key: np.asarray(value, dtype=np.float32) for key, value in raw.items()}


def load_view_calib(dataset, sample_name: str, view_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Load per-view intr/extr; legacy views 0/1 are stored in 0_1.json."""
    view_id = int(view_id)
    intr_path = dataset.intr_path % (sample_name, view_id)
    extr_path = dataset.extr_path % (sample_name, view_id)
    if os.path.isfile(intr_path) and os.path.isfile(extr_path):
        return (
            np.load(intr_path).astype(np.float32),
            np.load(extr_path).astype(np.float32),
        )

    json_path = _legacy_stereo_json_path(dataset.data_root, sample_name)
    if not os.path.isfile(json_path):
        raise FileNotFoundError(
            f"missing calib for view {view_id}: neither "
            f"({intr_path}, {extr_path}) nor {json_path}"
        )
    parm = _load_legacy_stereo_json(dataset.data_root, sample_name)
    if view_id == 0:
        return parm["intr0"], parm["extr0"]
    if view_id == 1:
        return parm["intr1"], parm["extr1"]
    raise FileNotFoundError(
        f"view {view_id} has no {view_id}_intrinsic.npy and is not in {json_path}"
    )


def novel_view_camera_dict(
    extr: np.ndarray,
    intr: np.ndarray,
    height: int,
    width: int,
    cfg_dataset,
) -> dict:
    """Build novel_view camera tensors (unbatched) from 3x4 extr + 3x3 intr."""
    R = np.array(extr[:3, :3], dtype=np.float32).reshape(3, 3).T
    T = np.array(extr[:3, 3], dtype=np.float32)
    fov_x = focal2fov(float(intr[0, 0]), width)
    fov_y = focal2fov(float(intr[1, 1]), height)
    proj = getProjectionMatrix(
        znear=cfg_dataset.znear,
        zfar=cfg_dataset.zfar,
        fovX=fov_x,
        fovY=fov_y,
        K=intr,
        h=height,
        w=width,
    ).transpose(0, 1)
    world_view = torch.tensor(
        getWorld2View2(R, T, np.array(cfg_dataset.trans), cfg_dataset.scale)
    ).transpose(0, 1)
    full_proj = world_view.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    camera_center = world_view.inverse()[3, :3]
    return {
        "width": width,
        "height": height,
        "FovX": fov_x,
        "FovY": fov_y,
        "world_view_transform": world_view,
        "full_proj_transform": full_proj,
        "camera_center": camera_center,
    }


def camera_to_batched_cuda(camera: dict, device: torch.device) -> dict:
    out = {}
    for key, value in camera.items():
        if key in {"width", "height"}:
            out[key] = torch.tensor([int(value)], device=device)
            continue
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value)
        if value.dim() in (0, 1, 2):
            value = value.unsqueeze(0)
        out[key] = value.to(device)
    return out


def interpolate_novel_camera(
    dataset,
    sample_name: str,
    view_a: int,
    view_b: int,
    t: float,
    cfg_dataset,
    device: torch.device,
    *,
    height: int | None = None,
    width: int | None = None,
) -> dict:
    intr_a, extr_a = load_view_calib(dataset, sample_name, view_a)
    intr_b, extr_b = load_view_calib(dataset, sample_name, view_b)
    extr, intr = blend_extr_intr_slerp(extr_a, intr_a, extr_b, intr_b, t)

    if height is None or width is None:
        src_id = int(cfg_get(cfg_dataset, "source_id", [0])[0])
        img = dataset.load_single_view(
            sample_name,
            src_id,
            hr_img=dataset.opt.use_hr_img,
            require_mask=False,
            require_pts=False,
            require_init=False,
        )[0]
        height, width = int(img.shape[0]), int(img.shape[1])
    camera = novel_view_camera_dict(extr, intr, int(height), int(width), cfg_dataset)
    return camera_to_batched_cuda(camera, device)
