from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_precomputed_sparse_matcher_loads_npz(tmp_path):
    from saw_splat.sapd.precomputed import PrecomputedSparseMatcher

    sample_dir = tmp_path / "sample_a"
    sample_dir.mkdir()
    np.savez(
        sample_dir / "cam_0_cam_1.npz",
        pts_i=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        pts_j=np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32),
        scores=np.array([0.9, 0.8], dtype=np.float32),
    )

    result = PrecomputedSparseMatcher(tmp_path).load("sample_a", 0, 1)

    assert result["available"] is True
    assert result["pts_i"].shape == (2, 2)
    assert result["pts_j"].shape == (2, 2)
    assert np.allclose(result["scores"], np.array([0.9, 0.8], dtype=np.float32))
    assert result["path"].endswith("sample_a/cam_0_cam_1.npz")


def test_precomputed_sparse_matcher_reports_missing_file(tmp_path):
    from saw_splat.sapd.precomputed import PrecomputedSparseMatcher

    result = PrecomputedSparseMatcher(tmp_path).load("missing_sample", 0, 1)

    assert result["available"] is False
    assert result["pts_i"].shape == (0, 2)
    assert result["pts_j"].shape == (0, 2)
    assert result["scores"].shape == (0,)


def test_online_sparse_matcher_returns_points_scores_and_timing():
    from saw_splat.sapd.matcher import OnlineSparseMatcher

    def fake_match_pair(extractor, matcher, image0, image1, device="cpu", **preprocess):
        assert image0.shape == (1, 3, 8, 8)
        assert image1.shape == (1, 3, 8, 8)
        feats0 = {
            "keypoints": torch.tensor(
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32
            )
        }
        feats1 = {
            "keypoints": torch.tensor(
                [[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], dtype=torch.float32
            )
        }
        matches01 = {
            "matches": [torch.tensor([[0, 1], [2, 0]], dtype=torch.long)],
            "scores": [torch.tensor([0.91, 0.77], dtype=torch.float32)],
            "stop": 4,
        }
        return feats0, feats1, matches01

    matcher = OnlineSparseMatcher(
        extractor=object(),
        lightglue=object(),
        match_pair_fn=fake_match_pair,
        device="cpu",
        max_keypoints=128,
    )
    result = matcher.match(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 8, 8))

    assert result["available"] is True
    assert result["backend"] == "superpoint_lightglue"
    assert result["pts_i"].shape == (2, 2)
    assert result["pts_j"].shape == (2, 2)
    assert np.allclose(result["scores"], np.array([0.91, 0.77], dtype=np.float32))
    assert result["keypoint_count_l"] == 3
    assert result["keypoint_count_r"] == 3
    assert result["match_count"] == 2
    assert result["lightglue_stop"] == 4
    assert result["match_ms"] >= 0.0
