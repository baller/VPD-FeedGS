from __future__ import annotations

from pathlib import Path
import time
import torch

from .affine_calibration import robust_affine_depth_calibration
from .matcher import OnlineSparseMatcher
from .triangulation import triangulate_matches


class SAPDPipeline:
    """Sparse-Anchored Pseudo Depth pipeline with online SuperPoint + LightGlue matching."""

    def __init__(
        self,
        cache_root: str | Path | None = None,
        matcher: OnlineSparseMatcher | None = None,
        min_matches: int = 64,
        min_inliers: int = 32,
        min_inlier_ratio: float = 0.20,
        ransac_iters: int = 128,
        affine_space: str = "inverse_depth",
        inlier_thresh: float = 0.03,
        max_reproj_error: float = 5.0,
        max_keypoints: int = 2048,
        match_resize: int | None = 1024,
        superpoint_detection_threshold: float = 0.0005,
        superpoint_nms_radius: int = 4,
        lightglue_filter_threshold: float = 0.1,
        lightglue_depth_confidence: float = 0.95,
        lightglue_width_confidence: float = 0.99,
        device: str | torch.device | None = None,
    ) -> None:
        del cache_root
        self.matcher = matcher or OnlineSparseMatcher(
            max_keypoints=max_keypoints,
            match_resize=match_resize,
            superpoint_detection_threshold=superpoint_detection_threshold,
            superpoint_nms_radius=superpoint_nms_radius,
            lightglue_filter_threshold=lightglue_filter_threshold,
            lightglue_depth_confidence=lightglue_depth_confidence,
            lightglue_width_confidence=lightglue_width_confidence,
            device=device,
        )
        self.min_matches = int(min_matches)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.ransac_iters = int(ransac_iters)
        self.affine_space = affine_space
        self.inlier_thresh = float(inlier_thresh)
        self.max_reproj_error = float(max_reproj_error)

    @staticmethod
    def _sync_if_cuda(tensor: torch.Tensor) -> None:
        if tensor.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(tensor.device)

    def __call__(
        self,
        data: dict,
        d_rel_l: torch.Tensor,
        d_rel_r: torch.Tensor,
    ) -> dict:
        match_result = self.matcher.match(data["lmain"]["img"], data["rmain"]["img"])
        return self._run_sparse(data, d_rel_l, d_rel_r, match_result)

    def _run_sparse(
        self,
        data: dict,
        d_rel_l: torch.Tensor,
        d_rel_r: torch.Tensor,
        match_result: dict,
    ) -> dict:
        if not match_result.get("available", False):
            raise RuntimeError("online matcher did not run")
        if match_result["pts_i"].shape[0] < self.min_matches:
            raise RuntimeError(
                f"not enough online matches: {match_result['pts_i'].shape[0]} < {self.min_matches}"
            )

        device = d_rel_l.device
        pts_l = torch.as_tensor(match_result["pts_i"], device=device, dtype=d_rel_l.dtype)
        pts_r = torch.as_tensor(match_result["pts_j"], device=device, dtype=d_rel_l.dtype)
        intr_l = data["lmain"]["intr"][0].to(device=device, dtype=d_rel_l.dtype)
        intr_r = data["rmain"]["intr"][0].to(device=device, dtype=d_rel_l.dtype)
        extr_l = _to_4x4(data["lmain"]["extr"][0].to(device=device, dtype=d_rel_l.dtype))
        extr_r = _to_4x4(data["rmain"]["extr"][0].to(device=device, dtype=d_rel_l.dtype))

        self._sync_if_cuda(d_rel_l)
        tri_start = time.perf_counter()
        tri = triangulate_matches(
            pts_l,
            pts_r,
            intr_l,
            extr_l,
            intr_r,
            extr_r,
            max_reproj_error=self.max_reproj_error,
        )
        self._sync_if_cuda(d_rel_l)
        triangulation_ms = (time.perf_counter() - tri_start) * 1000.0
        if int(tri["valid"].sum().item()) < self.min_inliers:
            raise RuntimeError(
                f"not enough triangulated SAPD anchors: {int(tri['valid'].sum().item())} < {self.min_inliers}"
            )

        self._sync_if_cuda(d_rel_l)
        calib_start = time.perf_counter()
        fit_l = robust_affine_depth_calibration(
            d_rel_l,
            tri["uv_i"],
            tri["z_i"],
            space=self.affine_space,
            ransac_iters=self.ransac_iters,
            inlier_thresh=self.inlier_thresh,
            min_inliers=self.min_inliers,
        )
        fit_r = robust_affine_depth_calibration(
            d_rel_r,
            tri["uv_j"],
            tri["z_j"],
            space=self.affine_space,
            ransac_iters=self.ransac_iters,
            inlier_thresh=self.inlier_thresh,
            min_inliers=self.min_inliers,
        )
        self._sync_if_cuda(d_rel_l)
        calibration_ms = (time.perf_counter() - calib_start) * 1000.0
        if not fit_l["success"] or not fit_r["success"]:
            raise RuntimeError(
                "SAPD affine calibration failed: "
                f"left={fit_l['num_inliers']} right={fit_r['num_inliers']} "
                f"min={self.min_inliers}"
            )
        mean_inlier_ratio = 0.5 * (float(fit_l["inlier_ratio"]) + float(fit_r["inlier_ratio"]))
        if mean_inlier_ratio < self.min_inlier_ratio:
            raise RuntimeError(
                f"SAPD inlier ratio too low: {mean_inlier_ratio:.4f} < {self.min_inlier_ratio:.4f}"
            )

        return {
            "source_l": "sparse_anchor",
            "source_r": "sparse_anchor",
            "d_pseudo_l": fit_l["d_pseudo"].to(device=d_rel_l.device, dtype=d_rel_l.dtype),
            "d_pseudo_r": fit_r["d_pseudo"].to(device=d_rel_r.device, dtype=d_rel_r.dtype),
            "fit_l": fit_l,
            "fit_r": fit_r,
            "triangulation": tri,
            "raw_da3_ratio": 0.0,
            "mean_inlier_ratio": mean_inlier_ratio,
            "match_backend": match_result.get("backend", "unknown"),
            "keypoint_count_l": int(match_result.get("keypoint_count_l", 0)),
            "keypoint_count_r": int(match_result.get("keypoint_count_r", 0)),
            "match_count": int(match_result.get("match_count", pts_l.shape[0])),
            "valid_tri_count": int(tri["valid"].sum().item()),
            "match_ms": float(match_result.get("match_ms", 0.0)),
            "triangulation_ms": float(triangulation_ms),
            "calibration_ms": float(calibration_ms),
            "total_ms": float(match_result.get("match_ms", 0.0) + triangulation_ms + calibration_ms),
            "lightglue_stop": int(match_result.get("lightglue_stop", -1)),
        }


def _first_value(value):
    if isinstance(value, torch.Tensor):
        return value.flatten()[0].item()
    if isinstance(value, (list, tuple)):
        return value[0] if value else ""
    return value


def _to_4x4(extr: torch.Tensor) -> torch.Tensor:
    if extr.shape == (4, 4):
        return extr
    if extr.shape == (3, 4):
        bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=extr.device, dtype=extr.dtype)
        return torch.cat([extr, bottom], dim=0)
    raise ValueError(f"unsupported extrinsic shape: {tuple(extr.shape)}")

