from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_data():
    img = torch.zeros(1, 3, 8, 8)
    img[:, 0] = 0.5
    depth = torch.ones(1, 1, 8, 8)
    zeros = torch.zeros(1, 8, 8)
    ones = torch.ones(1, 1, 8, 8)
    return {
        "lmain": {
            "img": img.clone(),
            "xyz": torch.zeros(1, 64, 3),
            "rot_maps": torch.zeros(1, 4, 8, 8),
            "scale_maps": torch.ones(1, 3, 8, 8) * 0.01,
            "opacity_maps": torch.ones(1, 1, 8, 8) * 0.5,
            "pts_valid": torch.ones(1, 64, dtype=torch.bool),
        },
        "rmain": {
            "img": img.clone(),
            "xyz": torch.ones(1, 64, 3),
            "rot_maps": torch.zeros(1, 4, 8, 8),
            "scale_maps": torch.ones(1, 3, 8, 8) * 0.01,
            "opacity_maps": torch.ones(1, 1, 8, 8) * 0.5,
            "pts_valid": torch.ones(1, 64, dtype=torch.bool),
        },
        "novel_view": {
            "img": img.clone(),
            "img_pred": img.clone(),
            "scale_regular": torch.tensor(0.25),
        },
        "metric_depth_l": depth.clone(),
        "metric_depth_r": depth.clone(),
        "final_depth_l": depth.clone() * 1.1,
        "final_depth_r": depth.clone() * 1.2,
        "log_scale_l": torch.tensor([0.0]),
        "log_scale_r": torch.tensor([0.1]),
        "sapd": {
            "source_l": "sparse_anchor",
            "source_r": "raw_da3",
            "raw_da3_ratio": 0.5,
            "mean_inlier_ratio": 0.75,
            "d_pseudo_l": depth.clone(),
            "d_pseudo_r": depth.clone(),
            "fit_l": {"inlier_mask": torch.ones(64, dtype=torch.bool)},
            "fit_r": {"inlier_mask": torch.zeros(64, dtype=torch.bool)},
        },
        "bgl": {
            "delta_l": torch.zeros(1, 1, 8, 8) + 0.05,
            "delta_r": torch.zeros(1, 1, 8, 8) - 0.05,
            "ratio_l": torch.ones(1, 1, 8, 8) * 1.05,
            "ratio_r": torch.ones(1, 1, 8, 8) * 0.95,
        },
        "wgs": {
            "split_prior": torch.ones(1, 1, 8, 8) * 0.6,
            "split_mask": torch.tensor([[1, 0, 1, 0]]),
            "child_opacity": torch.ones(1, 1, 8, 8) * 0.2,
            "child_scale": torch.ones(1, 3, 8, 8) * 0.005,
        },
        "cam_id_l": 0,
        "cam_id_r": 1,
        "cam_id_n": 2,
    }


def test_compose_eval_panels_returns_expected_keys():
    from saw_splat.utils.visualization import compose_eval_panels

    data = _make_data()
    panels = compose_eval_panels(data, height=8, width=8)

    assert "overview" in panels
    assert "cmp_sapd" in panels
    assert "cmp_bgl" in panels
    assert "cmp_wgs" in panels
    for image in panels.values():
        assert isinstance(image, np.ndarray)
        assert image.ndim == 3


if __name__ == "__main__":
    test_compose_eval_panels_returns_expected_keys()
    print("visualization tests ok")
