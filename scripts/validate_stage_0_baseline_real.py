from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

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
from vpd_feedgs.config import load_config
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.loss_utils import ssim
from vpd_feedgs.model import build_pag_splat
from vpd_feedgs.rendering import pts2render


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


def to_rgb_uint8(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu()
    if arr.dim() == 4:
        arr = arr[0]
    if arr.min() < 0:
        arr = (arr * 0.5 + 0.5).clamp(0, 1)
    return (arr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float = 0.6) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def colorize(values: np.ndarray, label: str, cmap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    v_min = float(np.nanmin(values))
    v_max = float(np.nanmax(values))
    norm = np.zeros_like(values) if v_max - v_min < 1e-8 else np.clip((values - v_min) / (v_max - v_min), 0, 1)
    image = cv2.applyColorMap((norm * 255).astype(np.uint8), cmap)
    put_text(image, f"{label} [{v_min:.4f}, {v_max:.4f}]", (8, 24))
    return image


def resize_h(image: np.ndarray, target_h: int) -> np.ndarray:
    if image.shape[0] == target_h:
        return image
    target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def build_stage0_summary_cases() -> list[dict[str, str]]:
    return [
        {"name": "baseline_render", "group": "baseline"},
        {"name": "baseline_depth", "group": "baseline"},
        {"name": "baseline_geom", "group": "baseline"},
    ]


def make_overview(sample: dict, data: dict) -> np.ndarray:
    img_l = to_rgb_uint8(sample["lmain"]["img"])
    img_r = to_rgb_uint8(sample["rmain"]["img"])
    render = to_rgb_uint8(data["novel_view"]["img_pred"])
    gt = to_rgb_uint8(data["novel_view"]["img"])
    diff = to_rgb_uint8((data["novel_view"]["img_pred"] - data["novel_view"]["img"]).abs())
    depth = colorize(data["final_depth_l"][0, 0].detach().cpu().numpy(), "final_depth_l")
    geom = colorize(data["lmain"]["opacity_maps"][0, 0].detach().cpu().numpy(), "opacity_l")
    header = img_l.copy()
    put_text(header, f"Stage0 baseline sample={sample['name']}", (8, 24))
    put_text(header, f"cam_l={sample['cam_id_l']} cam_r={sample['cam_id_r']} cam_n={sample['cam_id_n']}", (8, 52))
    panels = [header, img_r, render, gt, diff, depth, geom]
    target_h = img_l.shape[0]
    return np.concatenate([resize_h(p, target_h) for p in panels], axis=1)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vpd_feedgs.yaml")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="insights/artifacts/stage_0_baseline_regression")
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
        sapd_pipeline=None,
        use_bgl=False,
        use_wgs=False,
    )
    model.eval()

    start = time.perf_counter()
    data = model(move_data_to_cuda(copy.deepcopy(sample)), is_train=False)
    data = pts2render(data, bg_color=cfg.dataset.bg_color)
    runtime = time.perf_counter() - start

    render = data["novel_view"]["img_pred"]
    gt = data["novel_view"]["img"]
    overview = make_overview(sample, data)
    image_path = out_dir / "stage_0_baseline_overview.jpg"
    cv2.imwrite(str(image_path), overview[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    summary = {
        "sample_name": sample["name"],
        "cam_id_l": sample["cam_id_l"],
        "cam_id_r": sample["cam_id_r"],
        "cam_id_n": sample["cam_id_n"],
        "psnr": float(psnr(render, gt).mean().item()),
        "ssim": float(ssim(render, gt).item()),
        "runtime_sec": float(runtime),
        "image_path": str(image_path.relative_to(ROOT)),
        "panels": [case["name"] for case in build_stage0_summary_cases()],
        "notes": [
            "This is the current baseline regression path with SAPD/BGL/WGS all off.",
            "The output image is intentionally simple and serves as the stable regression reference.",
        ],
    }
    json_path = out_dir / "stage_0_baseline_overview.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()
