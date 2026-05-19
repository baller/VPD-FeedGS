from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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
from vpd_feedgs.model import build_pag_splat


def to_rgb_uint8(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu()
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


def move_data_to_cuda(data: dict) -> dict:
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.unsqueeze(0).cuda() if value.dim() in (0, 1, 2, 3) else value.cuda()
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value

    return {
        "name": data["name"],
        "lmain": move(data["lmain"]),
        "rmain": move(data["rmain"]),
        "novel_view": move(data["novel_view"]),
        "cam_id_l": torch.tensor([data["cam_id_l"]]).cuda(),
        "cam_id_r": torch.tensor([data["cam_id_r"]]).cuda(),
        "cam_id_n": torch.tensor([data["cam_id_n"]]).cuda(),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vpd_feedgs.yaml")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="insights/artifacts/module_08_real_validation")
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
    sapd_pipeline = SAPDPipeline(
        min_matches=cfg.sapd.min_matches,
        min_inliers=cfg.sapd.min_inliers,
        min_inlier_ratio=cfg.sapd.min_inlier_ratio,
        ransac_iters=cfg.sapd.ransac_iters,
        affine_space=cfg.sapd.affine_space,
        inlier_thresh=cfg.sapd.inlier_thresh,
        max_keypoints=cfg.sapd.max_keypoints,
        match_resize=cfg.sapd.match_resize,
        superpoint_detection_threshold=cfg.sapd.superpoint_detection_threshold,
        superpoint_nms_radius=cfg.sapd.superpoint_nms_radius,
        lightglue_filter_threshold=cfg.sapd.lightglue_filter_threshold,
        lightglue_depth_confidence=cfg.sapd.lightglue_depth_confidence,
        lightglue_width_confidence=cfg.sapd.lightglue_width_confidence,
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
        use_bgl=True,
        bgl_delta_max=cfg.bgl.delta_max,
    )
    model.eval()
    data = move_data_to_cuda(sample)
    data = model(data, is_train=False)

    sapd = data["sapd"]
    bgl = data["bgl"]
    img_l = to_rgb_uint8(sample["lmain"]["img"])
    d_pseudo = data["metric_depth_l"][0, 0].detach().cpu().numpy()
    raw_delta = bgl["raw_delta_l"][0, 0].detach().cpu().numpy()
    delta = bgl["delta_l"][0, 0].detach().cpu().numpy()
    ratio = bgl["ratio_l"][0, 0].detach().cpu().numpy()
    final_depth = data["final_depth_l"][0, 0].detach().cpu().numpy()

    source_panel = img_l.copy()
    put_text(source_panel, f"sample={sample['name']} cam_l={sample['cam_id_l']} cam_r={sample['cam_id_r']}", (8, 24))
    put_text(source_panel, f"SAPD source L/R: {sapd['source_l']} / {sapd['source_r']}", (8, 52))
    put_text(source_panel, f"matches={sapd.get('match_count', 0)} valid={sapd.get('valid_tri_count', 0)}", (8, 80))
    put_text(source_panel, f"match_ms={sapd.get('match_ms', 0.0):.1f} total_ms={sapd.get('total_ms', 0.0):.1f}", (8, 108), scale=0.55)

    panels = [
        source_panel,
        colorize(d_pseudo, "d_pseudo_l"),
        colorize(raw_delta, "raw_delta_l", cmap=cv2.COLORMAP_TURBO),
        colorize(delta, "bounded_delta_l", cmap=cv2.COLORMAP_TURBO),
        colorize(ratio, "ratio_l"),
        colorize(final_depth, "final_depth_l"),
    ]
    target_h = source_panel.shape[0]
    resized = []
    for panel in panels:
        if panel.shape[0] != target_h:
            new_w = max(1, int(panel.shape[1] * target_h / panel.shape[0]))
            panel = cv2.resize(panel, (new_w, target_h), interpolation=cv2.INTER_LINEAR)
        resized.append(panel)
    summary_img = np.concatenate(resized, axis=1)

    ratio_lower = float(np.exp(-float(bgl["delta_max"])))
    ratio_upper = float(np.exp(float(bgl["delta_max"])))
    summary = {
        "sample_name": sample["name"],
        "cam_id_l": sample["cam_id_l"],
        "cam_id_r": sample["cam_id_r"],
        "sapd_source_l": sapd["source_l"],
        "sapd_source_r": sapd["source_r"],
        "bgl_mode": bgl["mode"],
        "match_count": int(sapd.get("match_count", 0)),
        "valid_tri_count": int(sapd.get("valid_tri_count", 0)),
        "match_ms": float(sapd.get("match_ms", 0.0)),
        "triangulation_ms": float(sapd.get("triangulation_ms", 0.0)),
        "calibration_ms": float(sapd.get("calibration_ms", 0.0)),
        "total_ms": float(sapd.get("total_ms", 0.0)),
        "delta_max": float(bgl["delta_max"]),
        "expected_ratio_min": ratio_lower,
        "expected_ratio_max": ratio_upper,
        "d_pseudo_l_min": float(d_pseudo.min()),
        "d_pseudo_l_max": float(d_pseudo.max()),
        "raw_delta_l_min": float(raw_delta.min()),
        "raw_delta_l_max": float(raw_delta.max()),
        "bounded_delta_l_min": float(delta.min()),
        "bounded_delta_l_max": float(delta.max()),
        "ratio_l_min": float(ratio.min()),
        "ratio_l_max": float(ratio.max()),
        "final_depth_l_min": float(final_depth.min()),
        "final_depth_l_max": float(final_depth.max()),
        "rollback_note": "If bounded log residual is too restrictive, compare against the existing direct depth residual path by setting method.use_bgl=false.",
    }
    image_path = out_dir / "module_08_real_validation.png"
    json_path = out_dir / "module_08_real_validation.json"
    cv2.imwrite(str(image_path), summary_img[:, :, ::-1])
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()
