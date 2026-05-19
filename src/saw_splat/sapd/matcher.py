from __future__ import annotations

import time

import numpy as np
import torch

from .precomputed import PrecomputedSparseMatcher


class OnlineSparseMatcher(torch.nn.Module):
    """Online SuperPoint + LightGlue matcher for the current stereo pair."""

    def __init__(
        self,
        backend: str = "superpoint_lightglue",
        max_keypoints: int = 2048,
        match_resize: int | None = 1024,
        superpoint_detection_threshold: float = 0.0005,
        superpoint_nms_radius: int = 4,
        lightglue_filter_threshold: float = 0.1,
        lightglue_depth_confidence: float = 0.95,
        lightglue_width_confidence: float = 0.99,
        device: str | torch.device | None = None,
        extractor=None,
        lightglue=None,
        match_pair_fn=None,
    ) -> None:
        super().__init__()
        if backend != "superpoint_lightglue":
            raise ValueError(f"unsupported online matcher backend: {backend}")
        self.backend = backend
        self.max_keypoints = int(max_keypoints)
        self.match_resize = match_resize
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.preprocess = {"resize": match_resize}

        if extractor is None or lightglue is None or match_pair_fn is None:
            from lightglue import LightGlue, SuperPoint, match_pair

            extractor = extractor or SuperPoint(
                max_num_keypoints=self.max_keypoints,
                detection_threshold=float(superpoint_detection_threshold),
                nms_radius=int(superpoint_nms_radius),
            )
            lightglue = lightglue or LightGlue(
                features="superpoint",
                filter_threshold=float(lightglue_filter_threshold),
                depth_confidence=float(lightglue_depth_confidence),
                width_confidence=float(lightglue_width_confidence),
            )
            match_pair_fn = match_pair

        self.extractor = extractor
        self.lightglue = lightglue
        self.match_pair_fn = match_pair_fn
        if hasattr(self.extractor, "eval"):
            self.extractor.eval()
        if hasattr(self.lightglue, "eval"):
            self.lightglue.eval()
        if hasattr(self.extractor, "to"):
            self.extractor.to(self.device)
        if hasattr(self.lightglue, "to"):
            self.lightglue.to(self.device)

    def _sync(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _prepare_image(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4 or image.shape[0] != 1:
            raise ValueError(f"OnlineSparseMatcher expects a single image pair, got {tuple(image.shape)}")
        image = image.detach().to(device=self.device, dtype=torch.float32)
        if float(image.min().detach().cpu()) < 0.0:
            image = image * 0.5 + 0.5
        return image.clamp(0.0, 1.0)

    @staticmethod
    def _first_match_tensor(value, device: torch.device) -> torch.Tensor:
        if isinstance(value, (list, tuple)):
            value = value[0] if value else torch.empty(0, 2, dtype=torch.long, device=device)
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, device=device)
        if value.dim() == 3:
            value = value[0]
        return value.to(device=device)

    @torch.no_grad()
    def match(self, image_l: torch.Tensor, image_r: torch.Tensor) -> dict:
        image_l = self._prepare_image(image_l)
        image_r = self._prepare_image(image_r)

        self._sync()
        start = time.perf_counter()
        feats_l, feats_r, matches_lr = self.match_pair_fn(
            self.extractor,
            self.lightglue,
            image_l,
            image_r,
            device=str(self.device),
            **self.preprocess,
        )
        self._sync()
        match_ms = (time.perf_counter() - start) * 1000.0

        keypoints_l = feats_l["keypoints"]
        keypoints_r = feats_r["keypoints"]
        if keypoints_l.dim() == 3:
            keypoints_l = keypoints_l[0]
        if keypoints_r.dim() == 3:
            keypoints_r = keypoints_r[0]

        matches = self._first_match_tensor(matches_lr.get("matches", []), keypoints_l.device).long()
        if matches.numel() == 0:
            pts_l = np.zeros((0, 2), dtype=np.float32)
            pts_r = np.zeros((0, 2), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
        else:
            scores = self._first_match_tensor(
                matches_lr.get("scores", torch.ones(matches.shape[0], device=matches.device)),
                matches.device,
            ).float()
            pts_l = keypoints_l[matches[:, 0]].detach().cpu().numpy().astype(np.float32)
            pts_r = keypoints_r[matches[:, 1]].detach().cpu().numpy().astype(np.float32)
            scores = scores.detach().cpu().numpy().astype(np.float32)

        stop = matches_lr.get("stop", -1)
        if isinstance(stop, torch.Tensor):
            stop = int(stop.detach().flatten()[0].cpu())
        else:
            stop = int(stop)

        return {
            "available": True,
            "backend": self.backend,
            "pts_i": pts_l,
            "pts_j": pts_r,
            "scores": scores,
            "keypoint_count_l": int(keypoints_l.shape[0]),
            "keypoint_count_r": int(keypoints_r.shape[0]),
            "match_count": int(pts_l.shape[0]),
            "match_ms": float(match_ms),
            "lightglue_stop": stop,
        }


class SparseMatcher(OnlineSparseMatcher):
    """Backward-compatible name for the online SAPD matcher."""

    def __init__(self, mode: str = "superpoint_lightglue", **kwargs) -> None:
        super().__init__(backend=mode, **kwargs)


def _first_value(value):
    if isinstance(value, torch.Tensor):
        return value.flatten()[0].item()
    if isinstance(value, (list, tuple)):
        return value[0] if value else 0
    return value
