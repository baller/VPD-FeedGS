from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_data(batch_size: int = 1, height: int = 4, width: int = 4):
    img = torch.linspace(-1.0, 1.0, steps=batch_size * 3 * height * width).view(batch_size, 3, height, width)
    xyz = torch.arange(batch_size * height * width * 3, dtype=torch.float32).view(batch_size, height * width, 3) * 0.01
    rot = torch.zeros(batch_size, 4, height, width, dtype=torch.float32)
    rot[:, 0] = 1.0
    scale = torch.ones(batch_size, 3, height, width, dtype=torch.float32) * 0.001
    opacity = torch.ones(batch_size, 1, height, width, dtype=torch.float32) * 0.5
    valid = torch.ones(batch_size, height * width, dtype=torch.bool)
    intr = torch.tensor([[[100.0, 0.0, 1.5], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    extr = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    return {
        "lmain": {
            "img": img.clone(),
            "xyz": xyz.clone(),
            "rot_maps": rot.clone(),
            "scale_maps": scale.clone(),
            "opacity_maps": opacity.clone(),
            "pts_valid": valid.clone(),
            "intr": intr.clone(),
            "extr": extr.clone(),
        },
        "rmain": {
            "img": img.clone(),
            "xyz": xyz.clone() + 1.0,
            "rot_maps": rot.clone(),
            "scale_maps": scale.clone(),
            "opacity_maps": opacity.clone(),
            "pts_valid": valid.clone(),
            "intr": intr.clone(),
            "extr": extr.clone(),
        },
        "novel_view": {"img_pred": None},
        "metric_depth_l": torch.ones(batch_size, 1, height, width),
        "metric_depth_r": torch.ones(batch_size, 1, height, width),
        "final_depth_l": torch.ones(batch_size, 1, height, width),
        "final_depth_r": torch.ones(batch_size, 1, height, width),
    }


def test_render_gaussians_accepts_parent_and_child_pack():
    from saw_splat.render.gaussian_renderer import concat_children, pack_parent_gaussians

    data = _make_data()
    parent = pack_parent_gaussians(data)
    child = {
        "xyz": torch.ones(1, 2, 3),
        "rgb": torch.ones(1, 2, 3) * 0.5,
        "rotation": torch.zeros(1, 2, 4),
        "scale": torch.ones(1, 2, 3) * 0.002,
        "opacity": torch.ones(1, 2, 1) * 0.25,
        "valid": torch.ones(1, 2, dtype=torch.bool),
    }

    merged = concat_children(parent, child)

    assert merged["xyz"].shape[1] == parent["xyz"].shape[1] + 2
    assert torch.allclose(merged["xyz"][0, : parent["xyz"].shape[1]], parent["xyz"][0])


def test_deterministic_wgs_builds_split_prior_and_child_pack():
    from saw_splat.wgs.child_generator import ConstrainedChildGenerator
    from saw_splat.wgs.split_prior import dual_domain_split_prior

    data = _make_data()
    split_prior = dual_domain_split_prior(data["lmain"]["img"], torch.ones(1, 1, 4, 4))
    split_mask = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.bool)
    parents = {
        "uv": torch.stack(torch.meshgrid(torch.arange(4), torch.arange(4), indexing="ij"), dim=-1)
        .reshape(1, 16, 2)
        .float(),
        "depth": torch.ones(1, 16, 1),
        "xyz": data["lmain"]["xyz"],
        "rotation": torch.nn.functional.normalize(data["lmain"]["rot_maps"].permute(0, 2, 3, 1).reshape(1, 16, 4), dim=-1),
        "scale": data["lmain"]["scale_maps"].permute(0, 2, 3, 1).reshape(1, 16, 3),
        "opacity": data["lmain"]["opacity_maps"].permute(0, 2, 3, 1).reshape(1, 16, 1),
        "rgb": data["lmain"]["img"].permute(0, 2, 3, 1).reshape(1, 16, 3) * 0.5 + 0.5,
    }
    gen = ConstrainedChildGenerator()
    children = gen(parents, split_mask, data["lmain"]["intr"], data["lmain"]["extr"])

    assert split_prior.shape == (1, 1, 4, 4)
    assert children["xyz"].shape[1] == split_mask.sum().item()
    assert torch.isfinite(children["xyz"]).all()


if __name__ == "__main__":
    test_render_gaussians_accepts_parent_and_child_pack()
    test_deterministic_wgs_builds_split_prior_and_child_pack()
    print("wgs integration tests ok")
