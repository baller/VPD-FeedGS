from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_project_unproject_roundtrip_identity_camera():
    from saw_splat.utils.camera import project_points, unproject_pixels

    intr = torch.tensor([[[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]]])
    extr = torch.eye(4).unsqueeze(0)
    uv = torch.tensor([[[32.0, 24.0], [42.0, 24.0], [32.0, 34.0]]])
    depth = torch.tensor([[2.0, 3.0, 4.0]])

    xyz = unproject_pixels(uv, depth, intr, extr)
    uv2, depth2, valid = project_points(xyz, intr, extr)

    assert torch.all(valid)
    assert torch.allclose(uv, uv2, atol=1e-4)
    assert torch.allclose(depth, depth2, atol=1e-4)


def test_depth_map_to_world_identity_camera_shape_and_values():
    from saw_splat.utils.camera import depth_map_to_world

    intr = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]])
    extr = torch.eye(4).unsqueeze(0)
    depth = torch.ones(1, 1, 2, 2) * 2.0

    xyz = depth_map_to_world(depth, intr, extr)

    expected = torch.tensor([[[0.0, 0.0, 2.0], [1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [1.0, 1.0, 2.0]]])
    assert xyz.shape == (1, 4, 3)
    assert torch.allclose(xyz, expected, atol=1e-4)


def test_camera_world_inverse_with_translation():
    from saw_splat.utils.camera import camera_to_world, world_to_camera

    extr = torch.eye(4).unsqueeze(0)
    extr[:, 0, 3] = 1.5
    points_world = torch.tensor([[[2.0, 0.0, 3.0], [4.0, -1.0, 6.0]]])

    points_cam = world_to_camera(points_world, extr)
    points_world2 = camera_to_world(points_cam, extr)

    assert torch.allclose(points_world, points_world2, atol=1e-5)


def test_triangulate_matches_recovers_known_points():
    from saw_splat.sapd.triangulation import triangulate_matches
    from saw_splat.utils.camera import project_points

    intr = torch.tensor([[100.0, 0.0, 32.0], [0.0, 100.0, 24.0], [0.0, 0.0, 1.0]])
    extr_l = torch.eye(4)
    extr_r = torch.eye(4)
    extr_r[0, 3] = -0.5
    xyz_world = torch.tensor([[0.0, 0.0, 5.0], [0.5, 0.25, 4.0], [-0.2, 0.1, 6.0]])

    uv_l, _, _ = project_points(xyz_world, intr, extr_l)
    uv_r, _, _ = project_points(xyz_world, intr, extr_r)

    result = triangulate_matches(uv_l, uv_r, intr, extr_l, intr, extr_r)

    assert result["valid"].shape == (3,)
    assert torch.all(result["valid"])
    assert torch.allclose(result["xyz_world"], xyz_world, atol=1e-3)
    assert torch.allclose(result["z_i"], xyz_world[:, 2], atol=1e-3)
