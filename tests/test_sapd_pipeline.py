from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _identity_batch(sample_name="sample_a", cam_l=0, cam_r=1):
    intr = torch.tensor([[[4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]]])
    extr_l = torch.eye(4)[:3].unsqueeze(0)
    extr_r = torch.eye(4)
    extr_r[0, 3] = -0.5
    image = torch.zeros(1, 3, 8, 8)
    return {
        "lmain": {"img": image, "intr": intr, "extr": extr_l},
        "rmain": {"img": image.clone(), "intr": intr.clone(), "extr": extr_r[:3].unsqueeze(0)},
        "novel_view": {"sample_name": [sample_name]},
        "cam_id_l": torch.tensor([cam_l]),
        "cam_id_r": torch.tensor([cam_r]),
    }


class _FixedMatcher:
    def __init__(self, pts_i, pts_j):
        self.pts_i = pts_i
        self.pts_j = pts_j

    def match(self, image_l, image_r):
        return {
            "available": True,
            "backend": "test_matcher",
            "pts_i": self.pts_i.numpy().astype(np.float32),
            "pts_j": self.pts_j.numpy().astype(np.float32),
            "scores": np.ones((self.pts_i.shape[0],), dtype=np.float32),
            "keypoint_count_l": int(self.pts_i.shape[0]),
            "keypoint_count_r": int(self.pts_j.shape[0]),
            "match_count": int(self.pts_i.shape[0]),
            "match_ms": 1.25,
            "lightglue_stop": 3,
        }


def test_sapd_pipeline_raises_when_online_matcher_has_too_few_matches():
    from saw_splat.sapd.pipeline import SAPDPipeline

    d_rel_l = torch.ones(1, 1, 8, 8)
    d_rel_r = torch.ones(1, 1, 8, 8) * 2.0

    pipeline = SAPDPipeline(
        matcher=_FixedMatcher(torch.zeros(1, 2), torch.zeros(1, 2)),
        min_matches=4,
        min_inliers=4,
    )

    try:
        pipeline(_identity_batch(), d_rel_l, d_rel_r)
    except RuntimeError as exc:
        assert "not enough online matches" in str(exc)
    else:
        raise AssertionError("SAPD must fail hard instead of falling back to raw DA3")


def test_sapd_pipeline_uses_sparse_anchor_from_online_matcher():
    from saw_splat.sapd.pipeline import SAPDPipeline
    from saw_splat.utils.camera import project_points, unproject_pixels

    batch = _identity_batch()
    uv_l_seed = torch.tensor([[[5.0, 4.0], [5.0, 5.0], [6.0, 4.0], [6.0, 5.0]]])
    z_seed = torch.tensor([[2.0, 4.0, 1.0, 2.0]])
    intr = batch["lmain"]["intr"][0]
    extr_l = torch.eye(4)
    extr_r = torch.eye(4)
    extr_r[0, 3] = -0.5
    xyz = unproject_pixels(uv_l_seed, z_seed, intr.unsqueeze(0), extr_l.unsqueeze(0))[0]
    uv_l, _, _ = project_points(xyz, intr, extr_l)
    uv_r, _, _ = project_points(xyz, intr, extr_r)

    d_rel_l = torch.ones(1, 1, 8, 8) * 0.5
    d_rel_r = torch.ones(1, 1, 8, 8) * 0.5
    uv_l_int = uv_l.round().long()
    uv_r_int = uv_r.round().long()
    z_l = z_seed[0]
    z_r = z_seed[0]
    for uv, z in zip(uv_l_int, z_l):
        if 0 <= uv[1] < 8 and 0 <= uv[0] < 8:
            d_rel_l[0, 0, uv[1], uv[0]] = 0.5 * (1.0 / z) + 0.1
    for uv, z in zip(uv_r_int, z_r):
        if 0 <= uv[1] < 8 and 0 <= uv[0] < 8:
            d_rel_r[0, 0, uv[1], uv[0]] = 0.5 * (1.0 / z) + 0.1

    pipeline = SAPDPipeline(
        matcher=_FixedMatcher(uv_l, uv_r),
        min_matches=4,
        min_inliers=4,
        inlier_thresh=1.0,
        ransac_iters=32,
    )
    result = pipeline(batch, d_rel_l, d_rel_r)

    assert result["source_l"] == "sparse_anchor"
    assert result["source_r"] == "sparse_anchor"
    assert result["raw_da3_ratio"] == 0.0
    assert result["fit_l"]["success"] is True
    assert result["fit_r"]["success"] is True
    assert result["d_pseudo_l"].shape == d_rel_l.shape
    assert result["match_count"] == 4
    assert result["valid_tri_count"] == 4
    assert result["match_ms"] == 1.25
    assert result["triangulation_ms"] >= 0.0
    assert result["calibration_ms"] >= 0.0
