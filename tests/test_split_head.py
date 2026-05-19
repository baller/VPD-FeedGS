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


if __name__ == "__main__":
    test_split_head_returns_probabilities_and_budget_loss()
    test_topk_split_mask_matches_budget()
    print("split head tests ok")
