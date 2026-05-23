from pathlib import Path
import sys

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class FakeGSRegresser(nn.Module):
    def forward(self, img, depth, img_feat):
        del img_feat
        bsz, _, height, width = depth.shape
        rot = torch.zeros(bsz, 4, height, width, dtype=depth.dtype, device=depth.device)
        rot[:, 0] = 1.0
        scale = torch.ones(bsz, 3, height, width, dtype=depth.dtype, device=depth.device) * 0.001
        opacity = torch.ones(bsz, 1, height, width, dtype=depth.dtype, device=depth.device) * 0.5
        raw_delta = torch.ones(bsz, 1, height, width, dtype=depth.dtype, device=depth.device) * 0.25
        return rot, scale, opacity, raw_delta


def test_bgl_gaussian_lifting_returns_parent_pack_with_bounded_depth():
    from saw_splat.bgl.gaussian_lifting import BGLGaussianLifting

    head = BGLGaussianLifting(FakeGSRegresser(), use_bgl=True, delta_max=0.10)
    img_lr = torch.zeros(2, 3, 4, 4)
    d_l = torch.ones(1, 1, 4, 4) * 2.0
    d_r = torch.ones(1, 1, 4, 4) * 3.0
    intr = torch.eye(3).unsqueeze(0)
    extr = torch.eye(4)[:3].unsqueeze(0)

    result = head(
        img_lr=img_lr,
        d_pseudo_l=d_l,
        d_pseudo_r=d_r,
        img_feat=(),
        intr_l=intr,
        intr_r=intr,
        extr_l=extr,
        extr_r=extr,
    )

    assert result["mode"] == "bounded_log"
    assert result["left"]["raw_delta"].shape == d_l.shape
    assert result["left"]["delta"].shape == d_l.shape
    assert result["left"]["d_final"].shape == d_l.shape
    assert result["left"]["xyz"].shape == (1, 16, 3)
    assert result["left"]["rot_maps"].shape == (1, 4, 4, 4)
    assert result["left"]["scale_maps"].shape == (1, 3, 4, 4)
    assert result["left"]["opacity_maps"].shape == (1, 1, 4, 4)
    assert torch.all(result["left"]["ratio"] <= torch.exp(torch.tensor(0.1001)))
    assert torch.all(result["left"]["ratio"] >= torch.exp(torch.tensor(-0.1001)))
    assert torch.allclose(result["left"]["d_final"], d_l * result["left"]["ratio"])


def test_bgl_gaussian_lifting_keeps_pseudo_depth_when_bgl_disabled():
    from saw_splat.bgl.gaussian_lifting import BGLGaussianLifting

    head = BGLGaussianLifting(FakeGSRegresser(), use_bgl=False)
    img_lr = torch.zeros(2, 3, 4, 4)
    d_l = torch.ones(1, 1, 4, 4) * 2.0
    d_r = torch.ones(1, 1, 4, 4) * 3.0
    intr = torch.eye(3).unsqueeze(0)
    extr = torch.eye(4)[:3].unsqueeze(0)

    result = head(
        img_lr=img_lr,
        d_pseudo_l=d_l,
        d_pseudo_r=d_r,
        img_feat=(),
        intr_l=intr,
        intr_r=intr,
        extr_l=extr,
        extr_r=extr,
    )

    assert result["mode"] == "pseudo_depth"
    assert "delta" not in result["left"]
    assert torch.allclose(result["left"]["d_final"], d_l)
    assert torch.allclose(result["right"]["d_final"], d_r)


def test_bgl_gaussian_lifting_can_update_delta_max_schedule_value():
    from saw_splat.bgl.gaussian_lifting import BGLGaussianLifting

    head = BGLGaussianLifting(FakeGSRegresser(), use_bgl=True, delta_max=0.30)
    assert head.delta_max == 0.30

    head.set_delta_max(0.10)

    assert head.delta_max == 0.10


if __name__ == "__main__":
    test_bgl_gaussian_lifting_returns_parent_pack_with_bounded_depth()
    test_bgl_gaussian_lifting_keeps_pseudo_depth_when_bgl_disabled()
    test_bgl_gaussian_lifting_can_update_delta_max_schedule_value()
    print("bgl gaussian lifting tests ok")
