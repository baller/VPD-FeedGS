from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_pag0307_data(batch_size: int = 1, height: int = 4, width: int = 4):
    img = torch.linspace(-1.0, 1.0, steps=batch_size * 3 * height * width).view(
        batch_size, 3, height, width
    )
    xyz = torch.arange(batch_size * height * width * 3, dtype=torch.float32).view(
        batch_size, height * width, 3
    ) * 0.01
    rot = torch.zeros(batch_size, height * width, 4, dtype=torch.float32)
    rot[..., 0] = 1.0
    scale = torch.ones(batch_size, height * width, 3, dtype=torch.float32) * 0.001
    opacity = torch.ones(batch_size, height * width, 1, dtype=torch.float32) * 0.5
    mask = torch.ones(batch_size, 1, height, width, dtype=torch.float32)
    intr = torch.tensor(
        [[[100.0, 0.0, 1.5], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    extr = torch.eye(4, dtype=torch.float32).unsqueeze(0)[:, :3]

    return {
        "lmain": {
            "img": img.clone(),
            "mask": mask.clone(),
            "xyz": xyz.clone(),
            "rot": rot.clone(),
            "scale": scale.clone(),
            "opacity": opacity.clone(),
            "intr": intr.clone(),
            "extr": extr.clone(),
        },
        "rmain": {
            "img": img.clone(),
            "mask": mask.clone(),
            "xyz": xyz.clone() + 1.0,
            "rot": rot.clone(),
            "scale": scale.clone(),
            "opacity": opacity.clone(),
            "intr": intr.clone(),
            "extr": extr.clone(),
        },
        "novel_view": {},
    }


def test_pag_splat_0307_wgs_adds_child_gaussian_pack():
    from pag_splat_0307.wgs import PAGSplat0307WGS

    data = _make_pag0307_data()
    prior_feat = torch.rand(1, 8, 4, 4)
    d_metric = torch.ones(1, 1, 4, 4)
    d_final = torch.ones(1, 1, 4, 4)

    wgs = PAGSplat0307WGS(
        enabled=True,
        version="deterministic",
        split_ratio=0.25,
        feature_weight=0.5,
        depth_weight=0.5,
    )
    out = wgs(
        data,
        prior_feat_l=prior_feat,
        d_metric_l=d_metric,
        d_final_l=d_final,
        intr_l=data["lmain"]["intr"],
        extr_l=data["lmain"]["extr"],
    )

    assert "wgs" in out
    assert "gaussian_pack" in out["novel_view"]
    assert out["wgs"]["split_prior"].shape == (1, 1, 4, 4)
    assert out["wgs"]["split_mask"].shape == (1, 16)
    assert out["wgs"]["child_count"] == 4
    assert out["novel_view"]["gaussian_pack"]["xyz"].shape[1] == 32 + 4


def test_pag_splat_0307_wgs_uses_reprojection_residual_component():
    from pag_splat_0307.wgs import PAGSplat0307WGS

    data = _make_pag0307_data(height=8, width=8)
    prior_feat = torch.zeros(1, 8, 4, 4)
    d_metric = torch.ones(1, 1, 8, 8)
    d_final = torch.ones(1, 1, 8, 8)
    reproj_residual = torch.zeros(1, 1, 4, 4)
    reproj_residual[:, :, :, 1:3] = 1.0

    wgs = PAGSplat0307WGS(
        enabled=True,
        version="deterministic",
        split_ratio=0.25,
        feature_weight=0.0,
        depth_weight=0.0,
        reprojection_weight=1.0,
    )
    out = wgs(
        data,
        prior_feat_l=prior_feat,
        d_metric_l=d_metric,
        d_final_l=d_final,
        intr_l=data["lmain"]["intr"],
        extr_l=data["lmain"]["extr"],
        reproj_residual_l=reproj_residual,
    )

    components = out["wgs"]["split_prior_components"]
    assert components["reprojection"].shape == (1, 1, 8, 8)
    assert out["wgs"]["split_prior"][..., 2:6].mean() > out["wgs"]["split_prior"][..., :2].mean()


def test_pag_splat_0307_learned_wgs_exposes_stable_training_schedule():
    from pag_splat_0307.wgs import PAGSplat0307WGS

    data = _make_pag0307_data(height=4, width=4)
    prior_feat = torch.rand(1, 8, 4, 4)
    d_metric = torch.ones(1, 1, 4, 4)
    d_final = torch.ones(1, 1, 4, 4)

    wgs = PAGSplat0307WGS(
        enabled=True,
        version="learned",
        split_ratio=0.25,
        learned_start_step=10,
        learned_ramp_steps=10,
        budget_weight=0.02,
        budget_warmup_steps=10,
        parent_feat_channels=8,
    )
    out0 = wgs(
        data,
        prior_feat_l=prior_feat,
        d_metric_l=d_metric,
        d_final_l=d_final,
        intr_l=data["lmain"]["intr"],
        extr_l=data["lmain"]["extr"],
        global_step=0,
    )

    assert out0["wgs"]["learned_gate"] == 0.0
    assert out0["wgs"]["budget_weight_effective"] == 0.0
    assert torch.allclose(out0["wgs"]["p_split"], out0["wgs"]["split_prior"])

    out30 = wgs(
        _make_pag0307_data(height=4, width=4),
        prior_feat_l=prior_feat,
        d_metric_l=d_metric,
        d_final_l=d_final,
        intr_l=data["lmain"]["intr"],
        extr_l=data["lmain"]["extr"],
        global_step=30,
    )
    assert out30["wgs"]["learned_gate"] == 1.0
    assert out30["wgs"]["budget_weight_effective"] == 0.02
    assert torch.allclose(
        out30["wgs"]["budget_loss_weighted_tensor"],
        out30["wgs"]["budget_loss_tensor"] * 0.02,
    )
