from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_split_head_returns_probabilities_and_budget_loss():
    from saw_splat.wgs.split_head import SplitHead, split_budget_loss

    head = SplitHead(parent_feat_channels=3, hidden_channels=8)
    parent_feat = torch.zeros(1, 3, 8, 8)
    split_prior = torch.zeros(1, 1, 8, 8)
    split_prior[:, :, :, 4:] = 1.0
    opacity = torch.ones(1, 1, 8, 8) * 0.5
    scale = torch.ones(1, 3, 8, 8) * 0.01
    depth_grad = torch.zeros(1, 1, 8, 8)

    p_split = head(parent_feat, split_prior, opacity, scale, depth_grad)
    loss = split_budget_loss(p_split, split_ratio=0.25)

    assert p_split.shape == (1, 1, 8, 8)
    assert torch.all(p_split >= 0)
    assert torch.all(p_split <= 1)
    assert torch.isfinite(loss)


def test_topk_split_mask_matches_budget():
    from saw_splat.wgs.split_head import topk_split_mask

    p_split = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
    mask = topk_split_mask(p_split, split_ratio=0.25)

    assert mask.shape == (1, 16)
    assert mask.sum().item() == 4
    assert mask[0, -1]
    assert mask[0, -4]
    assert not mask[0, 0]


def test_budget_scheduler_warms_up_and_scales_loss():
    from saw_splat.wgs.split_head import BudgetLossScheduler

    scheduler = BudgetLossScheduler(
        target_weight=0.2,
        warmup_steps=10,
        ramp_steps=20,
    )

    assert scheduler.weight_at(0) == 0.0
    assert 0.0 < scheduler.weight_at(15) < 0.2
    assert scheduler.weight_at(30) == 0.2
    assert torch.isfinite(scheduler.loss(torch.tensor(0.6), step=15))


def test_soft_wgs_modulator_outputs_gamma_and_continuous_parent_updates():
    from saw_splat.wgs.split_head import SoftWGSModulator

    modulator = SoftWGSModulator(gamma_scale_strength=0.25, gamma_opacity_strength=0.20)
    split_prior = torch.linspace(0.0, 1.0, steps=16).view(1, 1, 4, 4)
    scale = torch.ones(1, 3, 4, 4)
    opacity = torch.ones(1, 1, 4, 4) * 0.5

    result = modulator(split_prior, scale, opacity)

    assert result["gamma"].shape == (1, 1, 4, 4)
    assert torch.all(result["gamma"] >= 0.0)
    assert torch.all(result["gamma"] <= 1.0)
    assert result["scale"].shape == scale.shape
    assert result["opacity"].shape == opacity.shape
    assert result["scale"][..., -1, -1].mean() < result["scale"][..., 0, 0].mean()
    assert result["opacity"][..., -1, -1].mean() > result["opacity"][..., 0, 0].mean()


if __name__ == "__main__":
    test_split_head_returns_probabilities_and_budget_loss()
    test_topk_split_mask_matches_budget()
    test_budget_scheduler_warms_up_and_scales_loss()
    test_soft_wgs_modulator_outputs_gamma_and_continuous_parent_updates()
    print("split head tests ok")
