from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_script(name: str):
    path = ROOT / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_module"), path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _stub_pag_render_imports():
    module = types.ModuleType("pag_splat_0307.render")
    module.move_data_to_cuda = lambda data: data
    module.pag_pts2render = lambda data, **kwargs: data
    sys.modules["pag_splat_0307.render"] = module


def test_test_py_exposes_original_style_pag0307_cli():
    module = _load_script("test.py")
    parser = module.build_arg_parser()

    args = parser.parse_args([
        "-i",
        "s1a6",
        "--ckpt",
        "experiments/demo/ckpt/latest.pth",
        "--config",
        "config/pag_splat_0307.yaml",
        "--all-views",
        "--views",
        "2,3,4",
    ])

    assert args.input == "s1a6"
    assert args.all_views is True
    assert module.parse_views("2,3,4") == [2, 3, 4]
    assert module.parse_views("auto") is None

    packed = module._camera_to_device(
        {
            "height": 8,
            "width": 8,
            "FovX": torch.tensor(1.0),
            "FovY": torch.tensor(1.0),
            "world_view_transform": torch.eye(4),
            "full_proj_transform": torch.eye(4),
            "camera_center": torch.zeros(3),
        },
        torch.device("cpu"),
    )
    assert int(packed["height"][0]) == 8
    assert int(packed["width"][0]) == 8
    assert packed["world_view_transform"].shape == (1, 4, 4)
    assert packed["camera_center"].shape == (1, 3)


def test_test_py_accepts_saw_splat_config_shape_and_exports_assets(tmp_path):
    from saw_splat.config import load_config

    module = _load_script("test.py")
    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    cfg.restore_ckpt = "experiments/saw_splat_0521/ckpt/iter30000.pth"
    data = {
        "lmain": {
            "img": torch.zeros(1, 3, 2, 2),
            "xyz": torch.arange(12, dtype=torch.float32).view(1, 4, 3),
            "rot_maps": torch.zeros(1, 4, 2, 2),
            "scale_maps": torch.ones(1, 3, 2, 2) * 0.01,
            "opacity_maps": torch.ones(1, 1, 2, 2) * 0.5,
            "pts_valid": torch.tensor([[True, False, True, False]]),
        },
        "rmain": {
            "img": torch.ones(1, 3, 2, 2),
            "xyz": torch.arange(12, 24, dtype=torch.float32).view(1, 4, 3),
            "rot_maps": torch.zeros(1, 4, 2, 2),
            "scale_maps": torch.ones(1, 3, 2, 2) * 0.02,
            "opacity_maps": torch.ones(1, 1, 2, 2) * 0.6,
            "pts_valid": torch.tensor([[True, True, False, False]]),
        },
        "novel_view": {},
    }

    kwargs = module.model_kwargs_from_cfg(cfg)
    pack = module.build_final_gaussian_pack(data)
    module.save_eval_assets(data, tmp_path / "sample")

    assert module.model_family_from_cfg(cfg) == "saw_splat"
    assert kwargs["enc_dims"] == list(cfg.model.encoder_dims)
    assert kwargs["rgb_encoder_dims"] == list(cfg.model.rgb_encoder_dims)
    assert kwargs["use_bgl"] is True
    assert kwargs["wgs_version"] == "deterministic"
    assert pack["xyz"].shape[1] == 4
    assert (tmp_path / "sample_points.ply").exists()
    assert (tmp_path / "sample_gaussians.pt").exists()


def test_run_interpolation_py_exposes_camera_blending_helpers():
    _stub_pag_render_imports()
    module = _load_script("run_interpolation.py")
    parser = module.build_arg_parser()
    args = parser.parse_args([
        "-i",
        "s1a6",
        "--ckpt",
        "experiments/demo/ckpt/latest.pth",
        "--config",
        "config/pag_splat_0307.yaml",
        "--views",
        "2,3",
        "--frames",
        "5",
    ])

    assert args.input == "s1a6"
    assert module.parse_views("2,3") == [2, 3]
    assert [module.pingpong_index(i, 4) for i in range(6)] == [0, 1, 2, 3, 2, 1]
    from saw_splat.inference_utils import (
        blend_extr_intr_slerp,
        camera_to_batched_cuda,
        expand_views_for_loop,
        interpolation_segment,
    )

    assert expand_views_for_loop([2, 3, 4], loop=False) == [2, 3, 4]
    assert expand_views_for_loop([2, 3, 4], loop=True) == [2, 3, 4, 3, 2]
    assert expand_views_for_loop([2, 3], loop=True) == [2, 3, 2]
    assert interpolation_segment(1, 5, [2, 3, 4]) == (2, 3, 0.5)

    extr_a = np.eye(3, 4, dtype=np.float32)
    extr_b = np.eye(3, 4, dtype=np.float32)
    extr_b[0, 3] = 1.0
    intr = np.eye(3, dtype=np.float32)
    extr_mid, intr_mid = blend_extr_intr_slerp(extr_a, intr, extr_b, intr, 0.5)
    assert extr_mid.shape == (3, 4)
    assert intr_mid.shape == (3, 3)

    packed = camera_to_batched_cuda(
        {
            "world_view_transform": torch.eye(4),
            "full_proj_transform": torch.eye(4),
            "camera_center": torch.zeros(3),
            "FovX": 1.0,
            "FovY": 1.0,
            "width": 8,
            "height": 8,
        },
        torch.device("cpu"),
    )
    assert int(packed["height"][0]) == 8
    assert int(packed["width"][0]) == 8
    assert packed["world_view_transform"].shape == (1, 4, 4)
    assert packed["camera_center"].shape == (1, 3)


def test_run_interpolation_accepts_saw_splat_config_shape():
    from saw_splat.config import load_config

    _stub_pag_render_imports()
    module = _load_script("run_interpolation.py")
    cfg = load_config(ROOT / "config" / "saw_splat.yaml")

    kwargs = module._pag_model_kwargs_from_cfg(cfg)
    saw_kwargs = module._saw_model_kwargs_from_cfg(cfg)

    assert module._model_family_from_cfg(cfg) == "saw_splat"
    assert kwargs["enc_dims"] == list(cfg.model.encoder_dims)
    assert kwargs["dec_dims"] == list(cfg.model.decoder_dims)
    assert kwargs["head_ch"] == cfg.model.parm_head_dim
    assert kwargs["wgs_version"] == cfg.wgs.version
    assert kwargs["wgs_depth_weight"] == cfg.wgs.depth_weight
    assert saw_kwargs["enc_dims"] == list(cfg.model.encoder_dims)
    assert saw_kwargs["rgb_encoder_dims"] == list(cfg.model.rgb_encoder_dims)
    assert saw_kwargs["use_bgl"] is True
    assert saw_kwargs["sapd_pipeline"] is not None
    assert saw_kwargs["use_wgs"] is True
    assert saw_kwargs["wgs_version"] == "deterministic"
    assert module._min_opacity_from_cfg(cfg) == 0.0
