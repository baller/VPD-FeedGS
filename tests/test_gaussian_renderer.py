from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_sample_data(batch_size: int = 1, height: int = 2, width: int = 2):
    img = torch.linspace(-1.0, 1.0, steps=batch_size * 3 * height * width).view(batch_size, 3, height, width)
    xyz = torch.arange(batch_size * height * width * 3, dtype=torch.float32).view(batch_size, height * width, 3) * 0.01
    rot = torch.zeros(batch_size, height * width, 4, dtype=torch.float32)
    rot[..., 0] = 1.0
    scale = torch.ones(batch_size, height * width, 3, dtype=torch.float32) * 0.001
    opacity = torch.ones(batch_size, height * width, 1, dtype=torch.float32) * 0.5
    valid = torch.tensor([[1, 0, 1, 1]], dtype=torch.bool).expand(batch_size, -1).clone()
    return {
        "lmain": {
            "img": img.clone(),
            "xyz": xyz.clone(),
            "rot_maps": rot.clone().permute(0, 2, 1).view(batch_size, 4, height, width),
            "scale_maps": scale.clone().permute(0, 2, 1).view(batch_size, 3, height, width),
            "opacity_maps": opacity.clone().permute(0, 2, 1).view(batch_size, 1, height, width),
            "pts_valid": valid.clone(),
        },
        "rmain": {
            "img": img.clone(),
            "xyz": xyz.clone() + 1.0,
            "rot_maps": rot.clone().permute(0, 2, 1).view(batch_size, 4, height, width),
            "scale_maps": scale.clone().permute(0, 2, 1).view(batch_size, 3, height, width),
            "opacity_maps": opacity.clone().permute(0, 2, 1).view(batch_size, 1, height, width),
            "pts_valid": valid.clone(),
        },
        "novel_view": {"img_pred": None},
    }


def test_pack_parent_gaussians_matches_flattening_layout():
    from saw_splat.render.gaussian_renderer import pack_parent_gaussians

    data = _make_sample_data()
    pack = pack_parent_gaussians(data)

    assert set(pack) >= {"xyz", "rgb", "rotation", "scale", "opacity", "valid"}
    assert pack["xyz"].shape == (1, 6, 3)
    assert pack["rgb"].shape == (1, 6, 3)
    assert pack["valid"].shape == (1, 6)
    assert torch.all(pack["rgb"] >= 0)
    assert torch.all(pack["rgb"] <= 1)
    assert pack["valid"].sum().item() == 6


def test_concat_children_appends_child_pack_without_dropping_parents():
    from saw_splat.render.gaussian_renderer import concat_children

    parent_pack = {
        "xyz": torch.zeros(1, 2, 3),
        "rgb": torch.zeros(1, 2, 3),
        "rotation": torch.zeros(1, 2, 4),
        "scale": torch.zeros(1, 2, 3),
        "opacity": torch.zeros(1, 2, 1),
        "valid": torch.tensor([[True, False]]),
    }
    child_pack = {
        "xyz": torch.ones(1, 1, 3),
        "rgb": torch.ones(1, 1, 3),
        "rotation": torch.ones(1, 1, 4),
        "scale": torch.ones(1, 1, 3),
        "opacity": torch.ones(1, 1, 1),
        "valid": torch.tensor([[True]]),
    }

    merged = concat_children(parent_pack, child_pack)

    assert merged["xyz"].shape == (1, 3, 3)
    assert torch.allclose(merged["xyz"][0, :2], parent_pack["xyz"][0])
    assert torch.allclose(merged["xyz"][0, 2], torch.ones(3))
    assert merged["valid"].shape == (1, 3)
    assert merged["valid"][0, 2]


if __name__ == "__main__":
    test_pack_parent_gaussians_matches_flattening_layout()
    test_concat_children_appends_child_pack_without_dropping_parents()
    print("gaussian renderer tests ok")
