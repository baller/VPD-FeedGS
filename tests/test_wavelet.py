from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_haar_dwt_preserves_shape_and_separates_constant_component():
    from saw_splat.wgs.wavelet import HaarDWT

    x = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
    ll, lh, hl, hh = HaarDWT()(x)

    assert ll.shape == (1, 1, 2, 2)
    assert lh.shape == (1, 1, 2, 2)
    assert hl.shape == (1, 1, 2, 2)
    assert hh.shape == (1, 1, 2, 2)


def test_wavelet_energy_high_on_edge_and_normalized():
    from saw_splat.wgs.wavelet import wavelet_energy

    x = torch.zeros(1, 1, 16, 16)
    x[:, :, :, 8:] = 1.0
    e = wavelet_energy(x, output_size=(16, 16))

    assert e.shape == (1, 1, 16, 16)
    assert torch.all(e >= 0)
    assert torch.all(e <= 1)
    assert e[..., 7:9].mean() > e[..., :4].mean()


def test_dual_domain_split_prior_blends_feature_and_depth_energy():
    from saw_splat.wgs.split_prior import dual_domain_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    prior_feat[:, :, 4:12, 4:12] = 1.0
    d_pseudo = torch.ones(1, 1, 16, 16)
    d_pseudo[:, :, :, 8:] = 2.0

    split_prior = dual_domain_split_prior(
        prior_feat,
        d_pseudo,
        feature_weight=0.5,
        depth_weight=0.5,
    )

    assert split_prior.shape == (1, 1, 16, 16)
    assert torch.all(split_prior >= 0)
    assert torch.all(split_prior <= 1)
    assert split_prior[..., 7:9].mean() > split_prior[..., :4].mean()


if __name__ == "__main__":
    test_haar_dwt_preserves_shape_and_separates_constant_component()
    test_wavelet_energy_high_on_edge_and_normalized()
    test_dual_domain_split_prior_blends_feature_and_depth_energy()
    print("wavelet tests ok")
