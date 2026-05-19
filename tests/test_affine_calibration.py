from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_inverse_depth_affine_recovers_synthetic_depth():
    from saw_splat.sapd.affine_calibration import robust_affine_depth_calibration

    height, width = 8, 8
    d_rel = torch.linspace(0.2, 1.0, steps=height * width).view(1, 1, height, width)
    inv_metric = 2.0 * d_rel + 0.1
    z_metric = 1.0 / inv_metric
    uv = torch.stack(
        torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy"),
        dim=-1,
    ).reshape(-1, 2).float()
    z_anchor = z_metric.view(-1)

    result = robust_affine_depth_calibration(
        d_rel,
        uv,
        z_anchor,
        space="inverse_depth",
        ransac_iters=32,
        inlier_thresh=1e-4,
        min_inliers=16,
    )

    assert result["success"] is True
    assert abs(result["a"] - 2.0) < 1e-3
    assert abs(result["b"] - 0.1) < 1e-3
    assert result["num_inliers"] == height * width
    assert torch.allclose(result["d_pseudo"], z_metric, atol=1e-4)


def test_inverse_depth_affine_rejects_outliers():
    from saw_splat.sapd.affine_calibration import robust_affine_depth_calibration

    height, width = 10, 10
    d_rel = torch.linspace(0.2, 1.0, steps=height * width).view(1, 1, height, width)
    z_metric = 1.0 / (1.5 * d_rel + 0.2)
    uv = torch.stack(
        torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy"),
        dim=-1,
    ).reshape(-1, 2).float()
    z_anchor = z_metric.view(-1).clone()
    z_anchor[::5] = z_anchor[::5] * 3.0

    result = robust_affine_depth_calibration(
        d_rel,
        uv,
        z_anchor,
        space="inverse_depth",
        ransac_iters=128,
        inlier_thresh=0.02,
        min_inliers=50,
    )

    assert result["success"] is True
    assert result["num_inliers"] >= 75
    assert result["inlier_ratio"] >= 0.75
    assert abs(result["a"] - 1.5) < 0.05
    assert abs(result["b"] - 0.2) < 0.05

