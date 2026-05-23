from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pag_splat_0307.dataset import StereoHumanDataset
from pag_splat_0307.model import build_pag_splat as build_pag0307_splat
from vpd_feedgs.config import load_config
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.loss_utils import ssim


def get_iter_label(ckpt_path: str) -> str:
    stem = Path(ckpt_path).stem
    if "latest" in stem.lower():
        return "latest"
    match = re.search(r"(\d{5,8})$", stem)
    if match:
        return f"iter_{int(match.group(1))}"
    return stem


def parse_views(value: str | None) -> list[int] | None:
    if value is None or value.lower() == "auto":
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def save_render(render: torch.Tensor, path: str) -> None:
    image = render[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype(np.uint8)
    cv2.imwrite(path, image[:, :, ::-1])


def depth_to_colormap(depth: torch.Tensor) -> np.ndarray:
    array = depth.squeeze().detach().float().cpu().numpy()
    d_min, d_max = float(array.min()), float(array.max())
    if d_max > d_min:
        norm = ((array - d_min) / (d_max - d_min) * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(array, dtype=np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


def _as_tensor(value, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        tensor = value
    else:
        tensor = torch.tensor(value)
    return tensor.to(device)


def _ensure_batched(value, device: torch.device) -> torch.Tensor:
    tensor = _as_tensor(value, device)
    if tensor.dim() in (0, 1, 2):
        return tensor.unsqueeze(0)
    return tensor


def blend_camera_tensors(camera_a: dict, camera_b: dict, t: float) -> dict:
    t = float(np.clip(t, 0.0, 1.0))
    out = {}
    for key in ["world_view_transform", "full_proj_transform", "camera_center", "FovX", "FovY"]:
        a = camera_a[key]
        b = camera_b[key]
        if not isinstance(a, torch.Tensor):
            a = torch.tensor(a)
        if not isinstance(b, torch.Tensor):
            b = torch.tensor(b)
        out[key] = (1.0 - t) * a + t * b
    out["width"] = camera_a["width"]
    out["height"] = camera_a["height"]
    return out


def _camera_to_device(camera: dict, device: torch.device) -> dict:
    out = {}
    for key, value in camera.items():
        if key in {"width", "height"}:
            out[key] = torch.tensor([int(value)], device=device)
        else:
            out[key] = _ensure_batched(value, device)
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PAG-Splat 0307 test entrypoint")
    parser.add_argument("-i", "--input", type=str, default="val", help="sequence name, e.g. s1a6")
    parser.add_argument("-v", "--view", type=int, default=3, help="target novel view")
    parser.add_argument("--all-views", action="store_true", help="render all requested views")
    parser.add_argument("--dynamic", action="store_true", help="render interpolated novel-view path")
    parser.add_argument("--views", type=str, default="auto", help="comma separated view ids, or auto")
    parser.add_argument("--interp", type=int, default=60, help="number of dynamic frames per sample")
    parser.add_argument("--loop", action="store_true", help="close the dynamic camera path")
    parser.add_argument("--ckpt", type=str, default=None, help="checkpoint path")
    parser.add_argument("--config", type=str, default="config/pag_splat_0307.yaml", help="yaml config path")
    parser.add_argument("--n-samples", type=int, default=0, help="max samples, 0 means all")
    parser.add_argument("--no-video", action="store_true", help="skip ffmpeg video generation")
    return parser


def configure_eval_cfg(cfg, args: argparse.Namespace, suffix: str):
    ckpt = args.ckpt or getattr(cfg, "restore_ckpt", None)
    if not ckpt:
        raise ValueError("checkpoint is required: pass --ckpt or set restore_ckpt in yaml")
    cfg.restore_ckpt = ckpt

    seq_name = args.input if args.input in {"train", "val"} or args.input.endswith("_process") else f"{args.input}_process"
    cfg.seq_name = seq_name
    cfg.dataset.val_novel_id = [int(args.view)]

    iter_label = get_iter_label(ckpt)
    ckpt_parent = Path(ckpt).parent.parent if Path(ckpt).parent.name == "ckpt" else Path("experiments") / cfg.name
    result_name = f"show_{seq_name}_{suffix}_{iter_label}"
    cfg.record.show_path = str(ckpt_parent / "test_result" / result_name)
    Path(cfg.record.show_path).mkdir(exist_ok=True, parents=True)
    return cfg


def cfg_get(config, key: str, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def model_family_from_cfg(cfg) -> str:
    method_name = str(cfg_get(cfg_get(cfg, "method", {}), "name", cfg_get(cfg, "name", "")))
    if method_name in {"saw_splat", "vpd_feedgs"} or str(cfg_get(cfg, "name", "")) == "vpd_feedgs":
        return "vpd_feedgs"
    return "pag_splat_0307"


def step_from_ckpt_path(path: str | None) -> int | None:
    if not path:
        return None
    match = re.search(r"iter(\d+)", Path(path).stem)
    return int(match.group(1)) if match else None


def min_opacity_from_cfg(cfg) -> float:
    return float(cfg_get(cfg.pagsplat, "min_opacity", 0.0))


def bgl_delta_max_from_cfg(cfg) -> float:
    bgl_cfg = cfg_get(cfg, "bgl", {})
    schedule = cfg_get(bgl_cfg, "delta_schedule", None)
    step = step_from_ckpt_path(cfg_get(cfg, "restore_ckpt", None))
    if schedule is not None and step is not None:
        enable = int(cfg_get(schedule, "enable_step", 5000))
        end = int(cfg_get(schedule, "end_step", 15000))
        start_delta = float(cfg_get(schedule, "start_delta", 0.30))
        end_delta = float(cfg_get(schedule, "end_delta", 0.10))
        if step < enable:
            return 0.0
        if step >= end or end <= enable:
            return end_delta
        progress = (step - enable) / float(end - enable)
        return start_delta + progress * (end_delta - start_delta)
    return float(cfg_get(bgl_cfg, "delta_max", 0.10))


def pag_model_kwargs_from_cfg(cfg) -> dict:
    pag_cfg = cfg.pagsplat
    model_cfg = cfg_get(cfg, "model", {})
    wgs_cfg = cfg_get(cfg, "wgs", {})
    method_cfg = cfg_get(cfg, "method", {})
    enc_dims = cfg_get(pag_cfg, "enc_dims", cfg_get(model_cfg, "encoder_dims", [128, 256, 512]))
    dec_dims = cfg_get(pag_cfg, "dec_dims", cfg_get(model_cfg, "decoder_dims", [128, 256, 512]))
    head_ch = cfg_get(pag_cfg, "head_ch", cfg_get(model_cfg, "parm_head_dim", 32))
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
        "gru_iters": cfg_get(pag_cfg, "gru_iters", 3),
        "gru_hidden_ch": cfg_get(pag_cfg, "gru_hidden_ch", 64),
        "use_wgs": bool(cfg_get(method_cfg, "use_wgs", False)),
        "wgs_version": cfg_get(wgs_cfg, "version", "deterministic"),
        "wgs_split_ratio": cfg_get(wgs_cfg, "split_ratio", 0.15),
        "wgs_feature_weight": cfg_get(wgs_cfg, "feature_weight", 0.4),
        "wgs_depth_weight": cfg_get(wgs_cfg, "depth_weight", 0.3),
        "wgs_reprojection_weight": cfg_get(wgs_cfg, "reprojection_weight", 0.3),
        "wgs_child_uv_radius": cfg_get(wgs_cfg, "child_uv_radius", 0.5),
        "wgs_child_log_depth_delta": cfg_get(wgs_cfg, "child_log_depth_delta", 0.05),
        "wgs_child_opacity_scale": cfg_get(wgs_cfg, "child_opacity_scale", 0.5),
        "wgs_min_opacity": min_opacity_from_cfg(cfg),
        "wgs_learned_start_step": cfg_get(wgs_cfg, "learned_start_step", 0),
        "wgs_learned_ramp_steps": cfg_get(wgs_cfg, "learned_ramp_steps", 0),
        "wgs_budget_weight": cfg_get(wgs_cfg, "budget_weight", 0.01),
        "wgs_budget_warmup_steps": cfg_get(wgs_cfg, "budget_warmup_steps", 0),
    }


def vpd_model_kwargs_from_cfg(cfg, device: str = "cuda") -> dict:
    from vpd_feedgs.inference_utils import bgl_delta_max_from_cfg, build_sapd_pipeline_from_cfg

    pag_cfg = cfg.pagsplat
    model_cfg = cfg_get(cfg, "model", {})
    wgs_cfg = cfg_get(cfg, "wgs", {})
    method_cfg = cfg_get(cfg, "method", {})
    return {
        "da3_checkpoint": pag_cfg.da3_checkpoint,
        "feat_channels": pag_cfg.feat_channels,
        "feat_stride": pag_cfg.feat_stride,
        "feat_layer": pag_cfg.feat_layer,
        "mlp_hidden": pag_cfg.mlp_hidden,
        "enc_dims": list(cfg_get(model_cfg, "encoder_dims", [32, 48, 96])),
        "dec_dims": list(cfg_get(model_cfg, "decoder_dims", [48, 64, 96])),
        "head_ch": cfg_get(model_cfg, "parm_head_dim", 32),
        "scale_max": pag_cfg.scale_max,
        "ckpt_path": cfg.restore_ckpt,
        "rgb_encoder_dims": list(cfg_get(model_cfg, "rgb_encoder_dims", [32, 48, 96])),
        "sapd_pipeline": build_sapd_pipeline_from_cfg(cfg, device=device),
        "use_bgl": bool(cfg_get(method_cfg, "use_bgl", False)),
        "bgl_delta_max": bgl_delta_max_from_cfg(cfg),
        "use_wgs": bool(cfg_get(method_cfg, "use_wgs", False)),
        "wgs_version": cfg_get(wgs_cfg, "version", "deterministic"),
        "wgs_split_ratio": cfg_get(wgs_cfg, "split_ratio", 0.15),
        "wgs_feature_weight": cfg_get(wgs_cfg, "feature_weight", 0.5),
        "wgs_depth_weight": cfg_get(wgs_cfg, "depth_weight", 0.5),
        "wgs_rgb_weight": cfg_get(wgs_cfg, "rgb_weight", 0.0),
        "wgs_reprojection_weight": cfg_get(wgs_cfg, "reprojection_weight", 0.0),
        "wgs_gamma_scale_strength": cfg_get(wgs_cfg, "gamma_scale_strength", 0.25),
        "wgs_gamma_opacity_strength": cfg_get(wgs_cfg, "gamma_opacity_strength", 0.20),
    }


def model_kwargs_from_cfg(cfg) -> dict:
    if model_family_from_cfg(cfg) == "vpd_feedgs":
        return vpd_model_kwargs_from_cfg(cfg)
    return pag_model_kwargs_from_cfg(cfg)


def build_model_from_cfg(cfg):
    if model_family_from_cfg(cfg) == "vpd_feedgs":
        from vpd_feedgs.inference_utils import apply_inference_schedules
        from vpd_feedgs.model import build_pag_splat as build_vpd_splat

        kwargs = vpd_model_kwargs_from_cfg(cfg, device="cuda")
        sapd = kwargs.pop("sapd_pipeline")
        model = build_vpd_splat(
            da3_checkpoint=kwargs["da3_checkpoint"],
            feat_channels=kwargs["feat_channels"],
            feat_stride=kwargs["feat_stride"],
            feat_layer=kwargs["feat_layer"],
            mlp_hidden=kwargs["mlp_hidden"],
            enc_dims=kwargs["enc_dims"],
            dec_dims=kwargs["dec_dims"],
            head_ch=kwargs["head_ch"],
            scale_max=kwargs["scale_max"],
            device="cuda",
            ckpt_path=kwargs["ckpt_path"],
            rgb_encoder_dims=kwargs["rgb_encoder_dims"],
            sapd_pipeline=sapd,
            use_bgl=kwargs["use_bgl"],
            bgl_delta_max=kwargs["bgl_delta_max"],
            use_wgs=kwargs["use_wgs"],
            wgs_version=kwargs["wgs_version"],
            wgs_split_ratio=kwargs["wgs_split_ratio"],
            wgs_feature_weight=kwargs["wgs_feature_weight"],
            wgs_depth_weight=kwargs["wgs_depth_weight"],
            wgs_rgb_weight=kwargs["wgs_rgb_weight"],
            wgs_reprojection_weight=kwargs["wgs_reprojection_weight"],
            wgs_gamma_scale_strength=kwargs["wgs_gamma_scale_strength"],
            wgs_gamma_opacity_strength=kwargs["wgs_gamma_opacity_strength"],
        )
        apply_inference_schedules(model, cfg)
    else:
        kwargs = pag_model_kwargs_from_cfg(cfg)
        model = build_pag0307_splat(
            da3_checkpoint=kwargs["da3_checkpoint"],
            feat_channels=kwargs["feat_channels"],
            feat_stride=kwargs["feat_stride"],
            feat_layer=kwargs["feat_layer"],
            mlp_hidden=kwargs["mlp_hidden"],
            enc_dims=kwargs["enc_dims"],
            dec_dims=kwargs["dec_dims"],
            head_ch=kwargs["head_ch"],
            scale_max=kwargs["scale_max"],
            device="cuda",
            ckpt_path=cfg.restore_ckpt,
            gru_iters=kwargs["gru_iters"],
            gru_hidden_ch=kwargs["gru_hidden_ch"],
            use_wgs=kwargs["use_wgs"],
            wgs_version=kwargs["wgs_version"],
            wgs_split_ratio=kwargs["wgs_split_ratio"],
            wgs_feature_weight=kwargs["wgs_feature_weight"],
            wgs_depth_weight=kwargs["wgs_depth_weight"],
            wgs_reprojection_weight=kwargs["wgs_reprojection_weight"],
            wgs_child_uv_radius=kwargs["wgs_child_uv_radius"],
            wgs_child_log_depth_delta=kwargs["wgs_child_log_depth_delta"],
            wgs_child_opacity_scale=kwargs["wgs_child_opacity_scale"],
            wgs_min_opacity=kwargs["wgs_min_opacity"],
            wgs_learned_start_step=kwargs["wgs_learned_start_step"],
            wgs_learned_ramp_steps=kwargs["wgs_learned_ramp_steps"],
            wgs_budget_weight=kwargs["wgs_budget_weight"],
            wgs_budget_warmup_steps=kwargs["wgs_budget_warmup_steps"],
        )

    if not os.path.exists(cfg.restore_ckpt):
        raise FileNotFoundError(f"checkpoint does not exist: {cfg.restore_ckpt}")
    ckpt = torch.load(cfg.restore_ckpt, map_location="cuda", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt.get("network", ckpt), strict=False)
    if missing:
        logging.warning("missing checkpoint keys: %s", missing[:8])
    if unexpected:
        logging.warning("unexpected checkpoint keys: %s", unexpected[:8])
    model.eval()
    model.prior_extractor.da3_net.eval()
    return model


def _flatten_map(tensor: torch.Tensor, channels: int) -> torch.Tensor:
    if tensor.dim() == 3:
        return tensor
    return tensor.permute(0, 2, 3, 1).reshape(tensor.shape[0], -1, channels)


def _view_gaussian_pack(data: dict, view_name: str) -> dict:
    view = data[view_name]
    batch_size = view["xyz"].shape[0]
    xyz = view["xyz"]
    rotation = view["rot"] if "rot" in view else _flatten_map(view["rot_maps"], 4)
    scale = view["scale"] if "scale" in view else _flatten_map(view["scale_maps"], 3)
    opacity = view["opacity"] if "opacity" in view else _flatten_map(view["opacity_maps"], 1)
    if "color_map" in view:
        rgb = _flatten_map(view["color_map"], 3)
    else:
        rgb_img = view["img"]
        if float(rgb_img.detach().min()) < 0.0:
            rgb_img = rgb_img * 0.5 + 0.5
        rgb = rgb_img.clamp(0.0, 1.0).permute(0, 2, 3, 1).reshape(batch_size, -1, 3)
    valid = view.get("pts_valid")
    if not isinstance(valid, torch.Tensor):
        valid = torch.ones(batch_size, xyz.shape[1], dtype=torch.bool, device=xyz.device)
    return {
        "xyz": xyz,
        "rgb": rgb.clamp(0.0, 1.0),
        "rotation": rotation,
        "scale": scale,
        "opacity": opacity,
        "valid": valid.bool(),
    }


def build_final_gaussian_pack(data: dict) -> dict:
    pack = data.get("novel_view", {}).get("gaussian_pack")
    if isinstance(pack, dict) and "xyz" in pack:
        out = {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in pack.items()
        }
    else:
        left = _view_gaussian_pack(data, "lmain")
        right = _view_gaussian_pack(data, "rmain")
        out = {
            key: torch.cat([left[key], right[key]], dim=1).detach().cpu()
            for key in ["xyz", "rgb", "rotation", "scale", "opacity", "valid"]
        }
    valid = out.get("valid")
    if isinstance(valid, torch.Tensor) and valid.shape[0] == 1:
        mask = valid[0].bool()
        for key in ["xyz", "rgb", "rotation", "scale", "opacity"]:
            if isinstance(out.get(key), torch.Tensor) and out[key].shape[:2] == valid.shape:
                out[key] = out[key][:, mask]
        out["valid"] = torch.ones(1, int(mask.sum().item()), dtype=torch.bool)
    return out


def save_point_cloud_ply(path: Path, xyz: torch.Tensor, rgb: torch.Tensor, valid: torch.Tensor | None = None) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    xyz_cpu = xyz[0].detach().float().cpu()
    rgb_cpu = (rgb[0].detach().float().cpu().clamp(0.0, 1.0) * 255).round().to(torch.uint8)
    if valid is not None:
        mask = valid[0].detach().bool().cpu()
        xyz_cpu = xyz_cpu[mask]
        rgb_cpu = rgb_cpu[mask]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {xyz_cpu.shape[0]}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(xyz_cpu.tolist(), rgb_cpu.tolist()):
            handle.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def save_eval_assets(data: dict, prefix: Path) -> None:
    pack = build_final_gaussian_pack(data)
    prefix.parent.mkdir(exist_ok=True, parents=True)
    torch.save(pack, f"{prefix}_gaussians.pt")
    save_point_cloud_ply(
        Path(f"{prefix}_points.ply"),
        pack["xyz"],
        pack["rgb"],
        pack.get("valid") if isinstance(pack.get("valid"), torch.Tensor) else None,
    )


def render_model_output(cfg, data: dict) -> dict:
    if model_family_from_cfg(cfg) == "vpd_feedgs":
        from vpd_feedgs.rendering import pts2render

        return pts2render(data, bg_color=cfg.dataset.bg_color)
    from pag_splat_0307.render import pag_pts2render

    return pag_pts2render(data, bg_color=cfg.dataset.bg_color, min_opacity=min_opacity_from_cfg(cfg))


class PAGSplat0307Tester:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.model = build_model_from_cfg(cfg)
        self.val_set = StereoHumanDataset(cfg.dataset, phase=cfg.seq_name)
        self.val_loader = DataLoader(self.val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)
        self.len_val = int(len(self.val_loader) / self.val_set.val_boost)
        self.val_iterator = iter(self.val_loader)

    def fetch_data(self):
        try:
            data = next(self.val_iterator)
        except StopIteration:
            self.val_iterator = iter(self.val_loader)
            data = next(self.val_iterator)
        return move_data_to_cuda(data)

    def detect_available_views(self, candidates: list[int] | None = None) -> list[int]:
        candidates = candidates or list(range(10))
        data_root = self.val_set.data_root
        sample = self.val_set.sample_list[0]
        param_dir = Path(data_root) / "parameter" / sample
        available = [vid for vid in candidates if (param_dir / f"{vid}_intrinsic.npy").exists()]
        if available:
            return available
        return list(getattr(self.cfg.dataset, "val_novel_id", [2, 3]))

    def render_one(self, data: dict) -> dict:
        with torch.no_grad():
            data = self.model(data, is_train=False)
            data = render_model_output(self.cfg, data)
        return data

    def val(self, n_samples: int = 0) -> None:
        total = self.len_val if n_samples <= 0 else min(n_samples, self.len_val)
        rows = []
        bg = torch.tensor(self.cfg.dataset.bg_color, device="cuda").view(1, 3, 1, 1)
        for _ in tqdm(range(total), desc="render"):
            data = self.render_one(self.fetch_data())
            render = data["novel_view"]["img_pred"].clamp(0, 1)
            gt = data["novel_view"]["img"].clamp(0, 1)
            cover = ((render - bg).abs().sum(dim=1, keepdim=True) > 1e-3).float()
            sample_name = data["novel_view"]["sample_name"][0]
            view_id = int(data["novel_view"]["view_id"][0].item())
            prefix = Path(self.cfg.record.show_path) / f"{sample_name}_{view_id:02d}"
            save_render(render, f"{prefix}.jpg")
            cv2.imwrite(f"{prefix}_cmp.jpg", np.concatenate([
                (render[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1],
                (gt[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1],
            ], axis=1))
            if "metric_depth_l" in data:
                cv2.imwrite(f"{prefix}_depth.png", depth_to_colormap(data["metric_depth_l"]))
            save_eval_assets(data, prefix)
            rows.append({
                "sample": sample_name,
                "view_id": view_id,
                "psnr": float(psnr(render, gt).mean().item()),
                "ssim": float(ssim(render, gt).item()),
                "coverage": float(cover.mean().item()),
            })
        self.save_metrics(rows)

    def save_metrics(self, rows: list[dict]) -> None:
        if not rows:
            return
        out_dir = Path(self.cfg.record.show_path)
        overall = {key: float(np.mean([row[key] for row in rows])) for key in ["psnr", "ssim", "coverage"]}
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump({"overall": overall, "samples": rows}, handle, indent=2)
        with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sample", "view_id", "psnr", "ssim", "coverage"])
            writer.writeheader()
            writer.writerows(rows)

    def val_all_views(self, views: list[int] | None) -> None:
        for view in self.detect_available_views(views):
            self.cfg.dataset.val_novel_id = [int(view)]
            self.val_set = StereoHumanDataset(self.cfg.dataset, phase=self.cfg.seq_name)
            self.val_loader = DataLoader(self.val_set, batch_size=self.cfg.batch_size, shuffle=False, num_workers=4)
            self.len_val = int(len(self.val_loader) / self.val_set.val_boost)
            self.val_iterator = iter(self.val_loader)
            self.val(n_samples=0)

    def collect_view_camera(self, view_id: int) -> dict:
        old = list(self.cfg.dataset.val_novel_id)
        self.cfg.dataset.val_novel_id = [int(view_id)]
        dataset = StereoHumanDataset(self.cfg.dataset, phase=self.cfg.seq_name)
        item = dataset[0]["novel_view"]
        self.cfg.dataset.val_novel_id = old
        return {key: item[key] for key in ["world_view_transform", "full_proj_transform", "camera_center", "FovX", "FovY", "width", "height"]}

    def val_dynamic(self, num_interp: int, views: list[int] | None, loop: bool) -> None:
        from vpd_feedgs.inference_utils import (
            apply_inference_schedules,
            expand_views_for_loop,
            interpolate_novel_camera,
            interpolation_segment,
        )

        view_ids = expand_views_for_loop(self.detect_available_views(views), loop=loop)
        if len(view_ids) < 2:
            raise RuntimeError("dynamic mode requires at least two available views")
        frame_idx = 0
        for data_idx in tqdm(range(self.len_val), desc="dynamic"):
            data_gs = self.fetch_data()
            sample_name = data_gs["novel_view"]["sample_name"]
            if isinstance(sample_name, (list, tuple)):
                sample_name = sample_name[0]
            apply_inference_schedules(self.model, self.cfg)
            with torch.no_grad():
                data_gs = self.model(data_gs, is_train=False)
            save_eval_assets(data_gs, Path(self.cfg.record.show_path) / f"{data_idx:04d}")
            device = data_gs["lmain"]["img"].device
            for interp_idx in range(num_interp):
                view_a, view_b, local_t = interpolation_segment(interp_idx, num_interp, view_ids)
                novel_cam = interpolate_novel_camera(
                    self.val_set,
                    sample_name,
                    view_a,
                    view_b,
                    local_t,
                    self.cfg.dataset,
                    device,
                )
                data_gs["novel_view"].update(novel_cam)
                result = render_model_output(self.cfg, data_gs)
                save_render(
                    result["novel_view"]["img_pred"],
                    f"{self.cfg.record.show_path}/{data_idx:04d}_{frame_idx:05d}.jpg",
                )
                frame_idx += 1


def make_video(show_path: str) -> None:
    files = sorted(Path(show_path).glob("*.jpg"))
    if not files:
        return
    out = Path(show_path) / "video.mp4"
    cmd = ["ffmpeg", "-y", "-framerate", "30", "-pattern_type", "glob", "-i", f"{show_path}/*.jpg", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s")
    args = build_arg_parser().parse_args(argv)
    suffix = "dynamic" if args.dynamic else "allviews" if args.all_views else f"v{args.view}"
    cfg = configure_eval_cfg(load_config(args.config), args, suffix)
    tester = PAGSplat0307Tester(cfg)
    views = parse_views(args.views)
    if args.dynamic:
        tester.val_dynamic(args.interp, views, args.loop)
    elif args.all_views:
        tester.val_all_views(views)
    else:
        tester.val(args.n_samples)
    if not args.no_video:
        make_video(cfg.record.show_path)


if __name__ == "__main__":
    main()
