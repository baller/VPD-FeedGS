from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_photometric_loss_returns_weighted_components():
    from saw_splat.losses.photometric import photometric_loss
    from saw_splat.loss_utils import l1_loss, ssim

    render = torch.zeros(1, 3, 16, 16)
    target = torch.ones(1, 3, 16, 16) * 0.25

    loss, metrics = photometric_loss(render, target, l1_weight=0.8, ssim_weight=0.2)

    expected_l1 = l1_loss(render, target)
    expected_ssim = 1.0 - ssim(render, target)
    assert torch.allclose(loss, 0.8 * expected_l1 + 0.2 * expected_ssim)
    assert set(metrics) == {"loss/rgb", "loss/l1", "loss/ssim"}
    assert metrics["loss/l1"] == float(expected_l1.detach())


def test_bounded_delta_regularization_and_chamfer_are_finite():
    from saw_splat.losses.regularization import (
        bounded_delta_regularization,
        chamfer_distance_loss,
    )

    delta = torch.tensor([[[[-0.1, 0.0], [0.05, 0.1]]]])
    assert torch.allclose(bounded_delta_regularization(delta), delta.abs().mean())

    xyz1 = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]])
    xyz2 = xyz1.clone()
    loss = chamfer_distance_loss(xyz1, xyz2, n_samples=2)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_anchor_chamfer_uses_only_sparse_corresponding_pixels():
    from saw_splat.losses.regularization import anchor_chamfer_distance_loss

    xyz_l = torch.tensor(
        [[
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0],
        ]]
    )
    xyz_r = torch.tensor(
        [[
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [-100.0, -100.0, -100.0],
            [-100.0, -100.0, -100.0],
            [-100.0, -100.0, -100.0],
            [-100.0, -100.0, -100.0],
        ]]
    )
    uv_l = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    uv_r = torch.tensor([[0.0, 0.0], [1.0, 0.0]])

    loss = anchor_chamfer_distance_loss(
        xyz_l,
        xyz_r,
        uv_l=uv_l,
        uv_r=uv_r,
        height=2,
        width=3,
    )

    assert torch.allclose(loss, torch.tensor(0.0))


def test_sparse_anchor_depth_loss_matches_log_depth_at_uv():
    from saw_splat.losses.sparse_anchor import sparse_anchor_depth_loss

    depth = torch.ones(1, 1, 4, 4) * 2.0
    uv = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    z_anchor = torch.tensor([2.0, 4.0])

    loss, metrics = sparse_anchor_depth_loss(depth, uv, z_anchor)

    expected = torch.abs(torch.log(torch.tensor(2.0)) - torch.log(z_anchor)).mean()
    assert torch.allclose(loss, expected)
    assert metrics["loss/anchor_depth"] == float(loss.detach())
    assert metrics["anchor/count"] == 2


def test_reprojection_depth_consistency_is_zero_for_identical_cameras():
    from saw_splat.losses.reprojection import reprojection_depth_consistency

    depth = torch.ones(1, 1, 4, 4) * 2.0
    intr = torch.eye(3).unsqueeze(0)
    extr = torch.eye(4)[:3].unsqueeze(0)

    loss, metrics = reprojection_depth_consistency(depth, depth, intr, extr, intr, extr)

    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)
    assert metrics["loss/reprojection_depth"] == float(loss.detach())
    assert metrics["reprojection/valid_ratio"] == 1.0


def test_compute_total_loss_aggregates_expected_metrics():
    from saw_splat.losses import compute_total_loss

    render = torch.zeros(1, 3, 4, 4)
    target = torch.ones(1, 3, 4, 4) * 0.25
    scale = torch.tensor(0.5)
    delta = torch.tensor([[[[0.1, -0.1], [0.0, 0.05]]]])

    loss, metrics = compute_total_loss(
        render,
        target,
        scale_regular=scale,
        delta=delta,
        scale_weight=0.1,
        delta_weight=0.2,
        chamfer=torch.tensor(0.0),
        chamfer_weight=0.0,
    )

    assert torch.isfinite(loss)
    assert set(metrics) == {
        "loss/rgb",
        "loss/l1",
        "loss/ssim",
        "loss/delta_reg",
        "loss/anchor_depth",
        "loss/reprojection_depth",
        "loss/scale",
        "loss/opacity",
        "loss/chamfer",
    }
    assert metrics["loss/anchor_depth"] == 0.0
    assert metrics["loss/reprojection_depth"] == 0.0
    assert metrics["loss/opacity"] == 0.0
    assert metrics["loss/scale"] == float(scale.detach())


def test_trainer_builds_anchor_and_reprojection_loss_inputs_from_sapd_data():
    from train import SAWSplatProjectTrainer

    depth_l = torch.ones(1, 1, 4, 4) * 2.0
    depth_r = torch.ones(1, 1, 4, 4) * 3.0
    intr = torch.eye(3).unsqueeze(0)
    extr = torch.eye(4)[:3].unsqueeze(0)
    data = {
        "final_depth_l": depth_l,
        "final_depth_r": depth_r,
        "lmain": {"intr": intr, "extr": extr},
        "rmain": {"intr": intr, "extr": extr},
        "sapd": {
            "source_l": "sparse_anchor",
            "triangulation": {
                "uv_i": torch.tensor([[1.0, 1.0], [2.0, 2.0]]),
                "z_i": torch.tensor([2.0, 100.0]),
            },
            "fit_l": {"inlier_mask": torch.tensor([True, False])},
        },
    }

    anchor_depth = SAWSplatProjectTrainer._anchor_depth_from_sapd(data)
    reprojection_depth = SAWSplatProjectTrainer._reprojection_depth_from_data(data)

    assert anchor_depth is not None
    assert torch.allclose(anchor_depth[0], depth_l)
    assert anchor_depth[1].shape == (1, 2)
    assert torch.allclose(anchor_depth[2], torch.tensor([2.0]))
    assert reprojection_depth is not None
    assert reprojection_depth[0] is depth_l
    assert reprojection_depth[1] is depth_r


if __name__ == "__main__":
    test_photometric_loss_returns_weighted_components()
    test_bounded_delta_regularization_and_chamfer_are_finite()
    test_anchor_chamfer_uses_only_sparse_corresponding_pixels()
    test_sparse_anchor_depth_loss_matches_log_depth_at_uv()
    test_reprojection_depth_consistency_is_zero_for_identical_cameras()
    test_compute_total_loss_aggregates_expected_metrics()
    test_trainer_builds_anchor_and_reprojection_loss_inputs_from_sapd_data()
    print("loss tests ok")
