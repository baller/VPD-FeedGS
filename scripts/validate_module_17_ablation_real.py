from __future__ import annotations

import copy
import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.datasets import build_pag_dataset
from saw_splat.sapd.pipeline import SAPDPipeline
from vpd_feedgs.config import load_config
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.model import build_pag_splat
from vpd_feedgs.rendering import pts2render
from vpd_feedgs.loss_utils import ssim


def move_data_to_cuda(data: dict) -> dict:
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.unsqueeze(0).cuda() if value.dim() in (0, 1, 2, 3) else value.cuda()
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value

    novel_view = {k: move(v) for k, v in data["novel_view"].items()}
    for key in ["FovX", "FovY", "width", "height"]:
        if key in novel_view and not isinstance(novel_view[key], torch.Tensor):
            novel_view[key] = torch.tensor([novel_view[key]], device="cuda")

    return {
        "name": data["name"],
        "lmain": move(data["lmain"]),
        "rmain": move(data["rmain"]),
        "novel_view": novel_view,
        "cam_id_l": torch.tensor([data["cam_id_l"]]).cuda(),
        "cam_id_r": torch.tensor([data["cam_id_r"]]).cuda(),
        "cam_id_n": torch.tensor([data["cam_id_n"]]).cuda(),
    }


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "item"):
            return float(value.detach().cpu().item())
        return float(value)
    except Exception:
        return None


def to_rgb_uint8(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu()
    if arr.dim() == 4:
        arr = arr[0]
    if arr.min() < 0:
        arr = (arr * 0.5 + 0.5).clamp(0, 1)
    return (arr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.58) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def colorize(values: np.ndarray, label: str, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    if values.ndim == 1:
        values = values.reshape(1, -1)
    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    norm = np.zeros_like(values) if v_max - v_min < 1e-8 else np.clip((values - v_min) / (v_max - v_min), 0, 1)
    image = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
    put_text(image, f"{label} [{v_min:.4f}, {v_max:.4f}]", (8, 24))
    return image


def strip_plot(values: np.ndarray, label: str, height: int = 128, width: int = 1024, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    values = np.asarray(values).reshape(-1)
    if values.size == 0:
        canvas = np.ones((height, width, 3), dtype=np.uint8) * 255
        put_text(canvas, f"{label} empty", (8, 24))
        return canvas
    if values.size != width:
        x_old = np.linspace(0.0, 1.0, values.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, width, dtype=np.float32)
        values = np.interp(x_new, x_old, values)
    values = values.reshape(1, -1)
    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    norm = np.zeros_like(values) if v_max - v_min < 1e-8 else np.clip((values - v_min) / (v_max - v_min), 0, 1)
    image = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    put_text(image, f"{label} [{v_min:.4f}, {v_max:.4f}]", (8, 24))
    return image


def resize_h(image: np.ndarray, target_h: int) -> np.ndarray:
    if image.shape[0] == target_h:
        return image
    target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def make_canvas(title: str, panels: list[np.ndarray], height: int) -> np.ndarray:
    resized = [resize_h(panel, height) for panel in panels]
    canvas = np.concatenate(resized, axis=1)
    put_text(canvas, title, (10, 26), scale=0.75)
    return canvas


def build_ablation_plan(full: bool = False) -> list[dict[str, Any]]:
    plan = [
        {
            "name": "sapd_none_scale_mlp",
            "group": "sapd",
            "use_sapd": False,
            "use_bgl": False,
            "use_wgs": False,
            "sapd_mode": "disabled",
            "bgl_delta_max": None,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "baseline with SAPD off",
        },
        {
            "name": "sapd_raw_da3",
            "group": "sapd",
            "use_sapd": True,
            "use_bgl": False,
            "use_wgs": False,
            "sapd_mode": "raw_da3",
            "bgl_delta_max": None,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "SAPD fallback path",
        },
        {
            "name": "sapd_affine_inverse_depth",
            "group": "sapd",
            "use_sapd": True,
            "use_bgl": False,
            "use_wgs": False,
            "sapd_mode": "sparse_anchor",
            "sapd_affine_space": "inverse_depth",
            "bgl_delta_max": None,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "default sparse anchor calibration",
        },
        {
            "name": "bgl_no_residual",
            "group": "bgl",
            "use_sapd": True,
            "use_bgl": False,
            "use_wgs": False,
            "sapd_mode": "sparse_anchor",
            "bgl_delta_max": None,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "direct residual rollback path",
        },
        {
            "name": "bgl_bounded_010",
            "group": "bgl",
            "use_sapd": True,
            "use_bgl": True,
            "use_wgs": False,
            "sapd_mode": "sparse_anchor",
            "bgl_delta_max": 0.10,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "bounded log residual at default delta",
        },
        {
            "name": "wgs_none",
            "group": "wgs",
            "use_sapd": True,
            "use_bgl": True,
            "use_wgs": False,
            "sapd_mode": "sparse_anchor",
            "bgl_delta_max": 0.10,
            "wgs_version": None,
            "feature_weight": None,
            "depth_weight": None,
            "note": "parent-only Gaussian pack",
        },
        {
            "name": "wgs_dual_wavelet_topk",
            "group": "wgs",
            "use_sapd": True,
            "use_bgl": True,
            "use_wgs": True,
            "sapd_mode": "sparse_anchor",
            "bgl_delta_max": 0.10,
            "wgs_version": "deterministic",
            "feature_weight": 0.5,
            "depth_weight": 0.5,
            "note": "dual-domain prior with hard top-K split",
        },
        {
            "name": "wgs_learned_split",
            "group": "wgs",
            "use_sapd": True,
            "use_bgl": True,
            "use_wgs": True,
            "sapd_mode": "sparse_anchor",
            "bgl_delta_max": 0.10,
            "wgs_version": "learned",
            "feature_weight": 0.5,
            "depth_weight": 0.5,
            "note": "untrained learned split head under the current code path",
        },
    ]
    if full:
        plan.extend(
            [
                {
                    "name": "sapd_affine_depth",
                    "group": "sapd",
                    "use_sapd": True,
                    "use_bgl": False,
                    "use_wgs": False,
                    "sapd_mode": "sparse_anchor",
                    "sapd_affine_space": "depth",
                    "bgl_delta_max": None,
                    "wgs_version": None,
                    "feature_weight": None,
                    "depth_weight": None,
                    "note": "sparse anchor calibration in depth space",
                },
                {
                    "name": "bgl_bounded_005",
                    "group": "bgl",
                    "use_sapd": True,
                    "use_bgl": True,
                    "use_wgs": False,
                    "sapd_mode": "sparse_anchor",
                    "bgl_delta_max": 0.05,
                    "wgs_version": None,
                    "feature_weight": None,
                    "depth_weight": None,
                    "note": "tighter residual bound",
                },
                {
                    "name": "bgl_bounded_020",
                    "group": "bgl",
                    "use_sapd": True,
                    "use_bgl": True,
                    "use_wgs": False,
                    "sapd_mode": "sparse_anchor",
                    "bgl_delta_max": 0.20,
                    "wgs_version": None,
                    "feature_weight": None,
                    "depth_weight": None,
                    "note": "looser residual bound",
                },
                {
                    "name": "wgs_image_gradient",
                    "group": "wgs",
                    "use_sapd": True,
                    "use_bgl": True,
                    "use_wgs": True,
                    "sapd_mode": "sparse_anchor",
                    "bgl_delta_max": 0.10,
                    "wgs_version": "deterministic",
                    "feature_weight": 1.0,
                    "depth_weight": 0.0,
                    "note": "feature-only split prior",
                },
                {
                    "name": "wgs_depth_wavelet",
                    "group": "wgs",
                    "use_sapd": True,
                    "use_bgl": True,
                    "use_wgs": True,
                    "sapd_mode": "sparse_anchor",
                    "bgl_delta_max": 0.10,
                    "wgs_version": "deterministic",
                    "feature_weight": 0.0,
                    "depth_weight": 1.0,
                    "note": "depth-only split prior",
                },
                {
                    "name": "wgs_feature_wavelet",
                    "group": "wgs",
                    "use_sapd": True,
                    "use_bgl": True,
                    "use_wgs": True,
                    "sapd_mode": "sparse_anchor",
                    "bgl_delta_max": 0.10,
                    "wgs_version": "deterministic",
                    "feature_weight": 0.75,
                    "depth_weight": 0.25,
                    "note": "feature-heavy split prior",
                },
            ]
        )
    return plan


def lpips_metric(render: torch.Tensor, target: torch.Tensor) -> float | None:
    try:
        from third_party.gaussian_splatting.lpipsPyTorch import lpips
    except Exception:
        return None

    render_ = render.clamp(0, 1) * 2.0 - 1.0
    target_ = target.clamp(0, 1) * 2.0 - 1.0
    try:
        value = lpips(render_, target_, net_type="alex")
        return float(value.detach().cpu().item())
    except Exception:
        return None


def get_sample_panel(data: dict, sample: dict, output_name: str, height: int) -> np.ndarray:
    img_l = to_rgb_uint8(sample["lmain"]["img"])
    img_r = to_rgb_uint8(sample["rmain"]["img"])
    gt = to_rgb_uint8(data["novel_view"]["img"])
    render = to_rgb_uint8(data["novel_view"]["img_pred"])

    title = img_l.copy()
    put_text(title, f"{output_name}  sample={sample['name']}", (8, 24))
    put_text(title, f"cam_l={sample['cam_id_l']} cam_r={sample['cam_id_r']} cam_n={sample['cam_id_n']}", (8, 52))
    put_text(title, f"SAPD={data.get('sapd', {}).get('source_l', 'off')} BGL={data.get('bgl', {}).get('mode', 'off')}", (8, 80))

    panels = [title, img_r, gt, render, to_rgb_uint8((data["novel_view"]["img_pred"] - data["novel_view"]["img"]).abs())]
    return make_canvas(output_name, panels, height)


def to_panel_image(data: dict, sample: dict, case_name: str, height: int, group: str) -> np.ndarray:
    img_l = to_rgb_uint8(sample["lmain"]["img"])
    img_r = to_rgb_uint8(sample["rmain"]["img"])
    gt = to_rgb_uint8(data["novel_view"]["img"])
    render = to_rgb_uint8(data["novel_view"]["img_pred"])
    diff = to_rgb_uint8((data["novel_view"]["img_pred"] - data["novel_view"]["img"]).abs())

    header = img_l.copy()
    put_text(header, f"{case_name}", (8, 24))
    put_text(header, f"group={group} sample={sample['name']}", (8, 52))
    put_text(header, f"cam_l={sample['cam_id_l']} cam_r={sample['cam_id_r']} cam_n={sample['cam_id_n']}", (8, 80))

    if "sapd" in data:
        sapd = data["sapd"]
        sapd_panel = np.concatenate(
            [
                to_rgb_uint8(sample["lmain"]["img"]),
                to_rgb_uint8(sample["rmain"]["img"]),
                colorize(data["metric_depth_l"][0, 0].detach().cpu().numpy(), "pseudo_l"),
                colorize(data["metric_depth_r"][0, 0].detach().cpu().numpy(), "pseudo_r"),
            ],
            axis=1,
        )
    else:
        sapd_panel = np.ones_like(img_l)

    if "bgl" in data:
        bgl = data["bgl"]
        bgl_panel = np.concatenate(
            [
                colorize(bgl["raw_delta_l"][0, 0].detach().cpu().numpy(), "raw_delta"),
                colorize(bgl["delta_l"][0, 0].detach().cpu().numpy(), "bounded_delta"),
                colorize(bgl["ratio_l"][0, 0].detach().cpu().numpy(), "ratio"),
                colorize(data["final_depth_l"][0, 0].detach().cpu().numpy(), "final_depth"),
            ],
            axis=1,
        )
    else:
        bgl_panel = np.ones_like(img_l)

    if "wgs" in data:
        wgs = data["wgs"]
        split_prior = wgs["split_prior"][0, 0].detach().cpu().numpy()
        split_mask = wgs["split_mask"][0].detach().cpu().numpy()
        child_opacity = wgs["child_opacity"][0, 0].detach().cpu().numpy()
        child_scale = wgs["child_scale"][0, 0].detach().cpu().numpy()
        wgs_panel = np.concatenate(
            [
                colorize(split_prior, "split_prior"),
                strip_plot(split_mask, "split_mask", height=128, width=1024),
                strip_plot(child_opacity, "child_opacity", height=128, width=1024),
                strip_plot(child_scale, "child_scale", height=128, width=1024),
            ],
            axis=0,
        )
    else:
        wgs_panel = np.ones_like(img_l)

    panels = [header, img_r, gt, render, diff, sapd_panel, bgl_panel, wgs_panel]
    return make_canvas(case_name, panels, height)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vpd_feedgs.yaml")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="insights/artifacts/module_17_ablation_matrix")
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--da3_checkpoint",
        default="/data/sifang/.cache/huggingface/hub/models--depth-anything--DA3-SMALL/snapshots/e08cab65ca0ec38e7826075418411ab90cab4da3",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_pag_dataset(cfg.dataset, phase="train")
    sample = dataset[args.index % len(dataset)]
    plan = build_ablation_plan(full=args.full)

    summaries: list[dict[str, Any]] = []
    canvases: list[np.ndarray] = []
    height = int(sample["lmain"]["img"].shape[-2])

    for case in plan:
        sapd_pipeline = None
        if case.get("use_sapd"):
            sapd_cfg = cfg.sapd
            sapd_affine_space = case.get("sapd_affine_space", sapd_cfg.affine_space)
            sapd_pipeline = SAPDPipeline(
                min_matches=sapd_cfg.min_matches,
                min_inliers=sapd_cfg.min_inliers,
                min_inlier_ratio=sapd_cfg.min_inlier_ratio,
                ransac_iters=sapd_cfg.ransac_iters,
                affine_space=sapd_affine_space,
                inlier_thresh=sapd_cfg.inlier_thresh,
                max_keypoints=sapd_cfg.max_keypoints,
                match_resize=sapd_cfg.match_resize,
                superpoint_detection_threshold=sapd_cfg.superpoint_detection_threshold,
                superpoint_nms_radius=sapd_cfg.superpoint_nms_radius,
                lightglue_filter_threshold=sapd_cfg.lightglue_filter_threshold,
                lightglue_depth_confidence=sapd_cfg.lightglue_depth_confidence,
                lightglue_width_confidence=sapd_cfg.lightglue_width_confidence,
                device="cuda",
            )

        model = build_pag_splat(
            da3_checkpoint=args.da3_checkpoint,
            feat_channels=cfg.pagsplat.feat_channels,
            feat_stride=cfg.pagsplat.feat_stride,
            feat_layer=cfg.pagsplat.feat_layer,
            mlp_hidden=cfg.pagsplat.mlp_hidden,
            enc_dims=list(cfg.model.encoder_dims),
            dec_dims=list(cfg.model.decoder_dims),
            head_ch=cfg.model.parm_head_dim,
            scale_max=cfg.pagsplat.scale_max,
            device="cuda",
            ckpt_path=None,
            rgb_encoder_dims=list(cfg.model.rgb_encoder_dims),
            sapd_pipeline=sapd_pipeline,
            use_bgl=bool(case.get("use_bgl", False)),
            bgl_delta_max=float(case["bgl_delta_max"]) if case.get("bgl_delta_max") is not None else cfg.bgl.delta_max,
            use_wgs=bool(case.get("use_wgs", False)),
            wgs_version=case.get("wgs_version", cfg.wgs.version),
            wgs_split_ratio=cfg.wgs.split_ratio,
            wgs_feature_weight=float(case["feature_weight"]) if case.get("feature_weight") is not None else cfg.wgs.feature_weight,
            wgs_depth_weight=float(case["depth_weight"]) if case.get("depth_weight") is not None else cfg.wgs.depth_weight,
        )
        model.eval()

        start = time.perf_counter()
        data = model(move_data_to_cuda(copy.deepcopy(sample)), is_train=False)
        data = pts2render(data, bg_color=cfg.dataset.bg_color)
        elapsed = time.perf_counter() - start

        render = data["novel_view"]["img_pred"]
        target = data["novel_view"]["img"]
        psnr_v = float(psnr(render, target).mean().item())
        ssim_v = float(ssim(render, target).item())
        lpips_v = lpips_metric(render, target)

        case_metrics: dict[str, Any] = {
            "name": case["name"],
            "group": case["group"],
            "note": case["note"],
            "psnr": psnr_v,
            "ssim": ssim_v,
            "lpips": lpips_v,
            "runtime_sec": float(elapsed),
            "sapd_source_l": data.get("sapd", {}).get("source_l"),
            "sapd_source_r": data.get("sapd", {}).get("source_r"),
            "inlier_ratio": safe_float(data.get("sapd", {}).get("mean_inlier_ratio")),
            "match_count": int(data.get("sapd", {}).get("match_count", 0)),
            "valid_tri_count": int(data.get("sapd", {}).get("valid_tri_count", 0)),
            "match_ms": safe_float(data.get("sapd", {}).get("match_ms")),
            "triangulation_ms": safe_float(data.get("sapd", {}).get("triangulation_ms")),
            "calibration_ms": safe_float(data.get("sapd", {}).get("calibration_ms")),
            "total_ms": safe_float(data.get("sapd", {}).get("total_ms")),
            "bgl_mode": data.get("bgl", {}).get("mode"),
            "delta_abs_mean": safe_float(data.get("bgl", {}).get("delta_l", torch.zeros_like(data["final_depth_l"])).abs().mean()),
            "ratio_min": safe_float(data.get("bgl", {}).get("ratio_l", torch.ones_like(data["final_depth_l"])).min()),
            "ratio_max": safe_float(data.get("bgl", {}).get("ratio_l", torch.ones_like(data["final_depth_l"])).max()),
            "wgs_version": data.get("wgs", {}).get("version"),
            "wgs_child_count": int(data.get("wgs", {}).get("child_count", 0)),
            "wgs_split_ratio_actual": safe_float(data.get("wgs", {}).get("split_ratio_actual")),
            "wgs_budget_loss": safe_float(data.get("wgs", {}).get("budget_loss")),
            "wgs_p_split_mean": safe_float(data.get("wgs", {}).get("p_split_mean")),
            "gaussian_pack_count": int(data["novel_view"]["gaussian_pack"]["xyz"].shape[1]) if "gaussian_pack" in data["novel_view"] else int(data["lmain"]["xyz"].shape[1] + data["rmain"]["xyz"].shape[1]),
            "image_path": f"module_17_ablation_matrix/{case['name']}.jpg",
        }
        summaries.append(case_metrics)

        canvas = to_panel_image(data, sample, case["name"], int(target.shape[-2]), case["group"])

        put_text(canvas, f"{case['name']} | PSNR {psnr_v:.2f} | SSIM {ssim_v:.3f}", (10, 24), scale=0.65)
        canvases.append(canvas)
        cv2.imwrite(str(out_dir / f"{case['name']}.jpg"), canvas[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    max_w = max(canvas.shape[1] for canvas in canvases)
    padded = []
    for canvas in canvases:
        if canvas.shape[1] < max_w:
            pad = max_w - canvas.shape[1]
            canvas = np.pad(canvas, ((0, 0), (0, pad), (0, 0)), mode="constant", constant_values=255)
        padded.append(canvas)
    overview = np.concatenate(padded, axis=0)
    overview_path = out_dir / "module_17_ablation_overview.jpg"
    cv2.imwrite(str(overview_path), overview[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    summary = {
        "sample_name": sample["name"],
        "cam_id_l": sample["cam_id_l"],
        "cam_id_r": sample["cam_id_r"],
        "cam_id_n": sample["cam_id_n"],
        "image_format": "jpg",
        "full_matrix": bool(args.full),
        "plan_count": len(plan),
        "overview_path": str(overview_path.relative_to(ROOT)),
        "cases": summaries,
        "lpips_status": "computed when weights are available; otherwise null",
        "plan_notes": [
            "This module keeps baseline code paths intact.",
            "Direct residual and raw DA3 paths are included as controlled rollback baselines.",
            "LPIPS is optional because local pretrained weights are not guaranteed in this workspace.",
        ],
    }
    json_path = out_dir / "module_17_ablation_matrix.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(overview_path)
    print(json_path)


if __name__ == "__main__":
    main()
