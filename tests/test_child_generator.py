from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_parents(batch_size: int = 1, num_parents: int = 4):
    uv = torch.tensor(
        [[[8.0, 8.0], [12.0, 8.0], [8.0, 12.0], [12.0, 12.0]]],
        dtype=torch.float32,
    ).expand(batch_size, -1, -1).contiguous()
    depth = torch.ones(batch_size, num_parents, 1, dtype=torch.float32) * 2.0
    xyz = torch.zeros(batch_size, num_parents, 3, dtype=torch.float32)
    rotation = torch.zeros(batch_size, num_parents, 4, dtype=torch.float32)
    rotation[..., 0] = 1.0
    scale = torch.ones(batch_size, num_parents, 3, dtype=torch.float32) * 0.4
    opacity = torch.ones(batch_size, num_parents, 1, dtype=torch.float32) * 0.8
    rgb = torch.linspace(0.1, 0.9, steps=num_parents, dtype=torch.float32).view(1, num_parents, 1).repeat(1, 1, 3)
    return {
        "uv": uv,
        "depth": depth,
        "xyz": xyz,
        "rotation": rotation,
        "scale": scale,
        "opacity": opacity,
        "rgb": rgb,
    }


def test_constrained_child_generator_respects_budgets_and_bounds():
    from saw_splat.wgs.child_generator import ConstrainedChildGenerator

    parents = _make_parents()
    split_mask = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
    intr = torch.tensor([[[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]]])
    extr = torch.eye(4).unsqueeze(0)
    gen = ConstrainedChildGenerator(uv_radius=0.5, log_depth_delta=0.05, opacity_scale=0.5)

    children = gen(parents, split_mask, intr, extr)

    assert children["uv"].shape[1] == 2
    assert children["depth"].shape[1] == 2
    assert torch.all((children["uv"] - parents["uv"][:, [0, 2]])[..., 0].abs() <= 0.5 + 1e-5)
    assert torch.all((children["uv"] - parents["uv"][:, [0, 2]])[..., 1].abs() <= 0.5 + 1e-5)
    assert torch.all(children["depth"] > 0)
    assert torch.all(children["scale"] <= parents["scale"][:, [0, 2]] + 1e-6)
    assert torch.all(children["opacity"] <= parents["opacity"][:, [0, 2]] * 0.5 + 1e-6)
    assert torch.allclose(children["rotation"].norm(dim=-1), torch.ones_like(children["rotation"][..., 0]), atol=1e-4)


def test_constrained_child_generator_returns_empty_pack_for_empty_mask():
    from saw_splat.wgs.child_generator import ConstrainedChildGenerator

    parents = _make_parents()
    split_mask = torch.zeros(1, 4, dtype=torch.bool)
    intr = torch.tensor([[[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]]])
    extr = torch.eye(4).unsqueeze(0)
    gen = ConstrainedChildGenerator()

    children = gen(parents, split_mask, intr, extr)

    assert children["uv"].shape[1] == 0
    assert children["depth"].shape[1] == 0
    assert children["xyz"].shape[1] == 0


def test_constrained_child_generator_accepts_training_extrinsics_3x4():
    from saw_splat.wgs.child_generator import ConstrainedChildGenerator

    parents = _make_parents()
    split_mask = torch.tensor([[1, 0, 0, 0]], dtype=torch.bool)
    intr = torch.tensor([[[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]]])
    extr = torch.eye(4)[:3].unsqueeze(0)
    gen = ConstrainedChildGenerator()

    children = gen(parents, split_mask, intr, extr)

    assert children["xyz"].shape == (1, 1, 3)
    assert torch.isfinite(children["xyz"]).all()


if __name__ == "__main__":
    test_constrained_child_generator_respects_budgets_and_bounds()
    test_constrained_child_generator_returns_empty_pack_for_empty_mask()
    test_constrained_child_generator_accepts_training_extrinsics_3x4()
    print("child generator tests ok")
