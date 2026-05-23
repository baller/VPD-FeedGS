from __future__ import annotations

import argparse
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pag_splat_0307.dataset import StereoHumanDataset
from pag_splat_0307.model import build_pag_splat as build_pag0307_splat
from vpd_feedgs.config import load_config
from vpd_feedgs.inference_utils import expand_views_for_loop, interpolation_segment


def get_iter_label(ckpt_path: str) -> str:
    stem = Path(ckpt_path).stem
    if "latest" in stem.lower():
        return "latest"
    match = re.search(r"(\d{5,8})$", stem)
    if match:
        return f"iter_{int(match.group(1))}"
    return stem


def parse_views(value: str) -> list[int]:
    views = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(views) < 2:
        raise argparse.ArgumentTypeError("--views must contain at least two ids")
    return views


def pingpong_index(frame_idx: int, num_views: int) -> int:
    if num_views <= 1:
        return 0
    period = 2 * (num_views - 1)
    pos = frame_idx % period
    return pos if pos < num_views else period - pos


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VPD-FeedGS / PAG-Splat interpolation renderer")
    parser.add_argument("-i", "--input", type=str, required=True, help="sequence name, e.g. s1a6")
    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint path")
    parser.add_argument("--config", type=str, default="config/pag_splat_0307.yaml", help="yaml config path")
    parser.add_argument("--views", type=str, default="2,3", help="comma separated camera ids used as key views")
    parser.add_argument("--frames", type=int, default=300, help="number of frames to render")
    parser.add_argument("--start", type=int, default=0, help="start sample/frame index")
    parser.add_argument("--loop", action="store_true", help="render a forward/backward loop through key views")
    parser.add_argument("--no-video", action="store_true", help="skip ffmpeg video generation")
    return parser


def _add_batch(value):
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0)
    if isinstance(value, dict):
        return {k: _add_batch(v) for k, v in value.items()}
    return value


def _camera_to_batched_cuda(camera: dict, device: torch.device) -> dict:
    out = {}
    for key, value in camera.items():
        if key in {"width", "height"}:
            out[key] = torch.tensor([int(value)], device=device)
            continue
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value)
        if value.dim() in (0, 1, 2):
            value = value.unsqueeze(0)
        out[key] = value.to(device)
    return out


def move_data_to_cuda(data: dict) -> dict:
    def _to_cuda(value):
        if isinstance(value, torch.Tensor):
            return value.cuda()
        if isinstance(value, dict):
            return {k: _to_cuda(v) for k, v in value.items()}
        return value

    for key in ["lmain", "rmain", "novel_view"]:
        if key in data:
            data[key] = {k: _to_cuda(v) for k, v in data[key].items()}
    return data


def _save_render(render: torch.Tensor, path: str) -> None:
    img = render[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    img = (img * 255).astype(np.uint8)
    cv2.imwrite(path, img[:, :, ::-1])


def _configure_cfg(cfg, args: argparse.Namespace, views: list[int]):
    ckpt = args.ckpt or getattr(cfg, "restore_ckpt", None)
    if not ckpt:
        raise ValueError("checkpoint is required: pass --ckpt or set restore_ckpt in yaml")
    cfg.restore_ckpt = ckpt
    cfg.seq_name = args.input if args.input in {"train", "val"} or args.input.endswith("_process") else f"{args.input}_process"
    cfg.dataset.val_novel_id = [int(views[0])]
    iter_label = get_iter_label(ckpt)
    ckpt_parent = Path(ckpt).parent.parent if Path(ckpt).parent.name == "ckpt" else Path("experiments") / cfg.name
    cfg.record.show_path = str(ckpt_parent / "test_result" / f"free_{cfg.seq_name}_{'_'.join(map(str, views))}_{iter_label}")
    Path(cfg.record.show_path).mkdir(exist_ok=True, parents=True)
    return cfg


def _cfg_get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _min_opacity_from_cfg(cfg) -> float:
    return float(_cfg_get(cfg.pagsplat, "min_opacity", 0.0))


def _model_family_from_cfg(cfg) -> str:
    method_name = str(_cfg_get(_cfg_get(cfg, "method", {}), "name", _cfg_get(cfg, "name", "")))
    if method_name in {"saw_splat", "vpd_feedgs"} or str(_cfg_get(cfg, "name", "")) == "vpd_feedgs":
        return "vpd_feedgs"
    return "pag_splat_0307"


def _step_from_ckpt_path(path: str | None) -> int | None:
    if not path:
        return None
    match = re.search(r"iter(\d+)", Path(path).stem)
    return int(match.group(1)) if match else None


def _pag_model_kwargs_from_cfg(cfg) -> dict:
    pag_cfg = cfg.pagsplat
    model_cfg = _cfg_get(cfg, "model", {})
    wgs_cfg = _cfg_get(cfg, "wgs", {})
    method_cfg = _cfg_get(cfg, "method", {})

    enc_dims = _cfg_get(pag_cfg, "enc_dims", _cfg_get(model_cfg, "encoder_dims", [128, 256, 512]))
    dec_dims = _cfg_get(pag_cfg, "dec_dims", _cfg_get(model_cfg, "decoder_dims", [128, 256, 512]))
    head_ch = _cfg_get(pag_cfg, "head_ch", _cfg_get(model_cfg, "parm_head_dim", 32))

    return {
        "da3_checkpoint": pag_cfg.da3_checkpoint,
        "feat_channels": pag_cfg.feat_channels,
        "feat_stride": pag_cfg.feat_stride,
        "feat_layer": pag_cfg.feat_layer,
        "mlp_hidden": pag_cfg.mlp_hidden,
        "enc_dims": list(enc_dims),
        "dec_dims": list(dec_dims),
        "head_ch": head_ch,
        "scale_max": pag_cfg.scale_max,
        "gru_iters": _cfg_get(pag_cfg, "gru_iters", 3),
        "gru_hidden_ch": _cfg_get(pag_cfg, "gru_hidden_ch", 64),
        "use_wgs": bool(_cfg_get(method_cfg, "use_wgs", False)),
        "wgs_version": _cfg_get(wgs_cfg, "version", "deterministic"),
        "wgs_split_ratio": _cfg_get(wgs_cfg, "split_ratio", 0.15),
        "wgs_feature_weight": _cfg_get(wgs_cfg, "feature_weight", 0.4),
        "wgs_depth_weight": _cfg_get(wgs_cfg, "depth_weight", 0.3),
        "wgs_reprojection_weight": _cfg_get(wgs_cfg, "reprojection_weight", 0.3),
        "wgs_child_uv_radius": _cfg_get(wgs_cfg, "child_uv_radius", 0.5),
        "wgs_child_log_depth_delta": _cfg_get(wgs_cfg, "child_log_depth_delta", 0.05),
        "wgs_child_opacity_scale": _cfg_get(wgs_cfg, "child_opacity_scale", 0.5),
        "wgs_min_opacity": _min_opacity_from_cfg(cfg),
        "wgs_learned_start_step": _cfg_get(wgs_cfg, "learned_start_step", 0),
        "wgs_learned_ramp_steps": _cfg_get(wgs_cfg, "learned_ramp_steps", 0),
        "wgs_budget_weight": _cfg_get(wgs_cfg, "budget_weight", 0.01),
        "wgs_budget_warmup_steps": _cfg_get(wgs_cfg, "budget_warmup_steps", 0),
    }


def _vpd_model_kwargs_from_cfg(cfg, device: str = "cuda") -> dict:
    from vpd_feedgs.inference_utils import bgl_delta_max_from_cfg, build_sapd_pipeline_from_cfg

    pag_cfg = cfg.pagsplat
    model_cfg = _cfg_get(cfg, "model", {})
    wgs_cfg = _cfg_get(cfg, "wgs", {})
    method_cfg = _cfg_get(cfg, "method", {})
    return {
        "da3_checkpoint": pag_cfg.da3_checkpoint,
        "feat_channels": pag_cfg.feat_channels,
        "feat_stride": pag_cfg.feat_stride,
        "feat_layer": pag_cfg.feat_layer,
        "mlp_hidden": pag_cfg.mlp_hidden,
        "enc_dims": list(_cfg_get(model_cfg, "encoder_dims", [32, 48, 96])),
        "dec_dims": list(_cfg_get(model_cfg, "decoder_dims", [48, 64, 96])),
        "head_ch": _cfg_get(model_cfg, "parm_head_dim", 32),
        "scale_max": pag_cfg.scale_max,
        "ckpt_path": cfg.restore_ckpt,
        "rgb_encoder_dims": list(_cfg_get(model_cfg, "rgb_encoder_dims", [32, 48, 96])),
        "sapd_pipeline": build_sapd_pipeline_from_cfg(cfg, device=device),
        "use_bgl": bool(_cfg_get(method_cfg, "use_bgl", False)),
        "bgl_delta_max": bgl_delta_max_from_cfg(cfg),
        "use_wgs": bool(_cfg_get(method_cfg, "use_wgs", False)),
        "wgs_version": _cfg_get(wgs_cfg, "version", "deterministic"),
        "wgs_split_ratio": _cfg_get(wgs_cfg, "split_ratio", 0.15),
        "wgs_feature_weight": _cfg_get(wgs_cfg, "feature_weight", 0.5),
        "wgs_depth_weight": _cfg_get(wgs_cfg, "depth_weight", 0.5),
        "wgs_rgb_weight": _cfg_get(wgs_cfg, "rgb_weight", 0.0),
        "wgs_reprojection_weight": _cfg_get(wgs_cfg, "reprojection_weight", 0.0),
        "wgs_gamma_scale_strength": _cfg_get(wgs_cfg, "gamma_scale_strength", 0.25),
        "wgs_gamma_opacity_strength": _cfg_get(wgs_cfg, "gamma_opacity_strength", 0.20),
    }


def _build_model(cfg):
    if _model_family_from_cfg(cfg) == "vpd_feedgs":
        from vpd_feedgs.inference_utils import apply_inference_schedules
        from vpd_feedgs.model import build_pag_splat as build_vpd_splat

        model_kwargs = _vpd_model_kwargs_from_cfg(cfg, device="cuda")
        sapd = model_kwargs.pop("sapd_pipeline")
        model = build_vpd_splat(
            da3_checkpoint=model_kwargs["da3_checkpoint"],
            feat_channels=model_kwargs["feat_channels"],
            feat_stride=model_kwargs["feat_stride"],
            feat_layer=model_kwargs["feat_layer"],
            mlp_hidden=model_kwargs["mlp_hidden"],
            enc_dims=model_kwargs["enc_dims"],
            dec_dims=model_kwargs["dec_dims"],
            head_ch=model_kwargs["head_ch"],
            scale_max=model_kwargs["scale_max"],
            device="cuda",
            ckpt_path=model_kwargs["ckpt_path"],
            rgb_encoder_dims=model_kwargs["rgb_encoder_dims"],
            sapd_pipeline=sapd,
            use_bgl=model_kwargs["use_bgl"],
            bgl_delta_max=model_kwargs["bgl_delta_max"],
            use_wgs=model_kwargs["use_wgs"],
            wgs_version=model_kwargs["wgs_version"],
            wgs_split_ratio=model_kwargs["wgs_split_ratio"],
            wgs_feature_weight=model_kwargs["wgs_feature_weight"],
            wgs_depth_weight=model_kwargs["wgs_depth_weight"],
            wgs_rgb_weight=model_kwargs["wgs_rgb_weight"],
            wgs_reprojection_weight=model_kwargs["wgs_reprojection_weight"],
            wgs_gamma_scale_strength=model_kwargs["wgs_gamma_scale_strength"],
            wgs_gamma_opacity_strength=model_kwargs["wgs_gamma_opacity_strength"],
        )
        apply_inference_schedules(model, cfg)
        if sapd is not None:
            logging.info("SAPD enabled for interpolation (sparse anchor depth calibration)")
    else:
        model_kwargs = _pag_model_kwargs_from_cfg(cfg)
        model = build_pag0307_splat(
            da3_checkpoint=model_kwargs["da3_checkpoint"],
            feat_channels=model_kwargs["feat_channels"],
            feat_stride=model_kwargs["feat_stride"],
            feat_layer=model_kwargs["feat_layer"],
            mlp_hidden=model_kwargs["mlp_hidden"],
            enc_dims=model_kwargs["enc_dims"],
            dec_dims=model_kwargs["dec_dims"],
            head_ch=model_kwargs["head_ch"],
            scale_max=model_kwargs["scale_max"],
            device="cuda",
            ckpt_path=cfg.restore_ckpt,
            gru_iters=model_kwargs["gru_iters"],
            gru_hidden_ch=model_kwargs["gru_hidden_ch"],
            use_wgs=model_kwargs["use_wgs"],
            wgs_version=model_kwargs["wgs_version"],
            wgs_split_ratio=model_kwargs["wgs_split_ratio"],
            wgs_feature_weight=model_kwargs["wgs_feature_weight"],
            wgs_depth_weight=model_kwargs["wgs_depth_weight"],
            wgs_reprojection_weight=model_kwargs["wgs_reprojection_weight"],
            wgs_child_uv_radius=model_kwargs["wgs_child_uv_radius"],
            wgs_child_log_depth_delta=model_kwargs["wgs_child_log_depth_delta"],
            wgs_child_opacity_scale=model_kwargs["wgs_child_opacity_scale"],
            wgs_min_opacity=model_kwargs["wgs_min_opacity"],
            wgs_learned_start_step=model_kwargs["wgs_learned_start_step"],
            wgs_learned_ramp_steps=model_kwargs["wgs_learned_ramp_steps"],
            wgs_budget_weight=model_kwargs["wgs_budget_weight"],
            wgs_budget_warmup_steps=model_kwargs["wgs_budget_warmup_steps"],
        )
    if not os.path.exists(cfg.restore_ckpt):
        raise FileNotFoundError(f"checkpoint does not exist: {cfg.restore_ckpt}")
    ckpt = torch.load(cfg.restore_ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(ckpt.get("network", ckpt), strict=False)
    model.eval()
    model.prior_extractor.da3_net.eval()
    return model


def _render_model_output(cfg, data: dict) -> dict:
    if _model_family_from_cfg(cfg) == "vpd_feedgs":
        from vpd_feedgs.rendering import pts2render

        return pts2render(data, bg_color=cfg.dataset.bg_color)
    from pag_splat_0307.render import pag_pts2render

    return pag_pts2render(data, bg_color=cfg.dataset.bg_color, min_opacity=_min_opacity_from_cfg(cfg))


def make_video(show_path: str) -> None:
    jpgs = sorted(Path(show_path).glob("*.jpg"))
    if not jpgs:
        return
    cmd = ["ffmpeg", "-y", "-framerate", "30", "-pattern_type", "glob", "-i", f"{show_path}/*.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(Path(show_path) / "rgb.mp4")]
    subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def render_interpolation(cfg, model, views: list[int], frames: int, start: int) -> None:
    from vpd_feedgs.inference_utils import apply_inference_schedules, interpolate_novel_camera

    dataset = StereoHumanDataset(cfg.dataset, phase=cfg.seq_name)
    if len(dataset.sample_list) == 0:
        raise RuntimeError(f"empty dataset for phase {cfg.seq_name}")

    source_ids = list(getattr(cfg.dataset, "source_id", [0, 1]))
    if len(source_ids) < 2:
        raise RuntimeError("dataset.source_id must contain two stereo input views (default 0,1)")

    for out_idx in tqdm(range(frames), desc="interpolate"):
        sample_idx = (start + out_idx) % len(dataset.sample_list)
        sample_name = dataset.sample_list[sample_idx]
        view_a, view_b, local_t = interpolation_segment(out_idx, frames, views)

        data = dataset.get_item(sample_idx, novel_id=[int(view_a)])
        data = _add_batch(data)
        data = move_data_to_cuda(data)
        device = data["lmain"]["img"].device

        apply_inference_schedules(model, cfg)
        with torch.no_grad():
            data = model(data, is_train=False)
            img_shape = data["lmain"]["img"].shape
            novel_h = int(img_shape[-2])
            novel_w = int(img_shape[-1])
            novel_cam = interpolate_novel_camera(
                dataset,
                sample_name,
                view_a,
                view_b,
                local_t,
                cfg.dataset,
                device,
                height=novel_h,
                width=novel_w,
            )
            data["novel_view"].update(novel_cam)
            data = _render_model_output(cfg, data)
        _save_render(data["novel_view"]["img_pred"], f"{cfg.record.show_path}/{out_idx:05d}.jpg")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s")
    args = build_arg_parser().parse_args(argv)
    views = expand_views_for_loop(parse_views(args.views), loop=args.loop)
    cfg = _configure_cfg(load_config(args.config), args, views)
    model = _build_model(cfg)
    render_interpolation(cfg, model, views, args.frames, args.start)
    if not args.no_video:
        make_video(cfg.record.show_path)


if __name__ == "__main__":
    main()
