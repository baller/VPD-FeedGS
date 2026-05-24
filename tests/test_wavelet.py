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


def test_dual_domain_split_prior_uses_feature_wavelet_energy():
    from saw_splat.wgs.split_prior import dual_domain_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    prior_feat[:, :, 4:12, 4:12] = 1.0
    d_pseudo = torch.ones(1, 1, 16, 16)
    d_pseudo[:, :, :, 8:] = 2.0

    split_prior = dual_domain_split_prior(
        prior_feat,
        d_pseudo,
        feature_weight=1.0,
        depth_weight=1.0,
    )

    assert split_prior.shape == (1, 1, 16, 16)
    assert torch.all(split_prior >= 0)
    assert torch.all(split_prior <= 1)
    assert split_prior[..., 7:9].mean() > split_prior[..., :4].mean()


def test_dual_domain_split_prior_ignores_depth_wavelet_edges():
    from saw_splat.wgs.split_prior import dual_domain_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    d_flat = torch.ones(1, 1, 16, 16)
    d_edge = d_flat.clone()
    d_edge[:, :, :, 8:] = 4.0

    prior_flat = dual_domain_split_prior(
        prior_feat,
        d_flat,
        feature_weight=1.0,
        depth_weight=1.0,
    )
    prior_edge = dual_domain_split_prior(
        prior_feat,
        d_edge,
        feature_weight=1.0,
        depth_weight=1.0,
    )

    assert torch.allclose(prior_flat, prior_edge)
    assert torch.count_nonzero(prior_edge) == 0


def test_fused_split_prior_uses_reprojection_residual_signal():
    from saw_splat.wgs.split_prior import fused_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    d_pseudo = torch.ones(1, 1, 16, 16)
    reproj_residual = torch.zeros(1, 1, 8, 8)
    reproj_residual[:, :, :, 3:5] = 2.0

    split_prior, components = fused_split_prior(
        prior_feat,
        d_pseudo,
        reproj_residual=reproj_residual,
        feature_weight=0.0,
        depth_weight=0.0,
        reprojection_weight=1.0,
        return_components=True,
    )

    assert split_prior.shape == (1, 1, 16, 16)
    assert components["feature"].shape == (1, 1, 16, 16)
    assert components["rgb"].shape == (1, 1, 16, 16)
    assert components["depth_gradient"].shape == (1, 1, 16, 16)
    assert components["reprojection"].shape == (1, 1, 16, 16)
    assert split_prior[..., 6:10].mean() > split_prior[..., :3].mean()


def test_fused_split_prior_depth_component_is_zero_for_depth_edges():
    from saw_splat.wgs.split_prior import fused_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    d_pseudo = torch.ones(1, 1, 16, 16)
    d_pseudo[:, :, :, 8:] = 3.0

    split_prior, components = fused_split_prior(
        prior_feat,
        d_pseudo,
        feature_weight=1.0,
        rgb_weight=0.0,
        depth_weight=1.0,
        reprojection_weight=0.0,
        return_components=True,
    )

    assert torch.count_nonzero(components["depth_gradient"]) == 0
    assert torch.count_nonzero(split_prior) == 0


def test_fused_split_prior_uses_rgb_high_frequency_component():
    from saw_splat.wgs.split_prior import fused_split_prior

    prior_feat = torch.zeros(1, 4, 16, 16)
    d_pseudo = torch.ones(1, 1, 16, 16)
    rgb = torch.zeros(1, 3, 16, 16)
    rgb[:, :, 4:12, 4:12] = 1.0

    split_prior, components = fused_split_prior(
        prior_feat,
        d_pseudo,
        rgb=rgb,
        feature_weight=0.0,
        rgb_weight=1.0,
        depth_weight=0.0,
        reprojection_weight=0.0,
        return_components=True,
    )

    assert set(components) == {"feature", "rgb", "depth_gradient", "reprojection"}
    assert split_prior.shape == (1, 1, 16, 16)
    assert split_prior[..., 4:12, 4:12].mean() > split_prior[..., :2, :2].mean()


if __name__ == "__main__":
    test_haar_dwt_preserves_shape_and_separates_constant_component()
    test_wavelet_energy_high_on_edge_and_normalized()
    test_dual_domain_split_prior_uses_feature_wavelet_energy()
    test_dual_domain_split_prior_ignores_depth_wavelet_edges()
    test_fused_split_prior_uses_reprojection_residual_signal()
    test_fused_split_prior_depth_component_is_zero_for_depth_edges()
    test_fused_split_prior_uses_rgb_high_frequency_component()
    print("wavelet tests ok")
