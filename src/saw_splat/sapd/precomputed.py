from __future__ import annotations

from pathlib import Path

import numpy as np


class PrecomputedSparseMatcher:
    """Load sparse match caches from cache/sapd/<sample>/cam_i_cam_j.npz."""

    def __init__(self, cache_root: str | Path):
        self.cache_root = Path(cache_root)

    def _empty(self, path: Path) -> dict:
        return {
            "available": False,
            "pts_i": np.zeros((0, 2), dtype=np.float32),
            "pts_j": np.zeros((0, 2), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "path": str(path),
        }

    def load(self, sample_name: str, cam_i, cam_j) -> dict:
        path = self.cache_root / str(sample_name) / f"cam_{cam_i}_cam_{cam_j}.npz"
        if not path.exists():
            return self._empty(path)

        data = np.load(path)
        pts_i = data["pts_i"].astype(np.float32)
        pts_j = data["pts_j"].astype(np.float32)
        if "scores" in data:
            scores = data["scores"].astype(np.float32)
        else:
            scores = np.ones((pts_i.shape[0],), dtype=np.float32)

        result = {
            "available": True,
            "pts_i": pts_i,
            "pts_j": pts_j,
            "scores": scores,
            "path": str(path),
        }
        for key in ["xyz_world", "z_i", "z_j", "inlier_mask"]:
            if key in data:
                result[key] = data[key]
        return result

