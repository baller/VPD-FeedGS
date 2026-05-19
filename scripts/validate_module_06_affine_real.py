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
from saw_splat.sapd.affine_calibration import robust_affine_depth_calibration
from saw_splat.sapd.triangulation import triangulate_matches
from vpd_feedgs.config import load_config
from vpd_feedgs.model import build_pag_splat


def to_rgb_uint8(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu()
    if arr.min() < 0:
        arr = (arr * 0.5 + 0.5).clamp(0, 1)
    return (arr.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def put_text_with_outline(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.6,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def load_da3_model(cfg, da3_checkpoint: str):
    model = build_pag_splat(
        da3_checkpoint=da3_checkpoint,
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
    )
    model.eval()
    model.prior_extractor.da3_net.eval()
    return model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/vpd_feedgs.yaml")
    parser.add_argument(
        "--da3_checkpoint",
        default="/data/sifang/.cache/huggingface/hub/models--depth-anything--DA3-SMALL/snapshots/e08cab65ca0ec38e7826075418411ab90cab4da3",
    )
    parser.add_argument("--output", default="insights/artifacts/module_06_real_validation")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ROOT / args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_pag_dataset(cfg.dataset, phase="train")
    sample = dataset[args.index % len(dataset)]
    lm = sample["lmain"]
    rm = sample["rmain"]
    img_l = to_rgb_uint8(lm["img"])
    img_r = to_rgb_uint8(rm["img"])

    left_gray = cv2.cvtColor(img_l, cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor(img_r, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=2000)
    kp_l, des_l = orb.detectAndCompute(left_gray, None)
    kp_r, des_r = orb.detectAndCompute(right_gray, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = [] if des_l is None or des_r is None else sorted(matcher.match(des_l, des_r), key=lambda m: m.distance)[:200]

    if matches:
        pts_l = np.array([kp_l[m.queryIdx].pt for m in matches], dtype=np.float32)
        pts_r = np.array([kp_r[m.trainIdx].pt for m in matches], dtype=np.float32)
    else:
        pts_l = np.zeros((0, 2), dtype=np.float32)
        pts_r = np.zeros((0, 2), dtype=np.float32)

    tri = triangulate_matches(
        torch.from_numpy(pts_l),
        torch.from_numpy(pts_r),
        lm["intr"],
        lm["extr"],
        rm["intr"],
        rm["extr"],
        min_depth=0.1,
        max_reproj_error=5.0,
    )

    model = load_da3_model(cfg, args.da3_checkpoint)
    _, _, d_rel_l, _ = model.prior_extractor(
        lm["img"].unsqueeze(0).cuda(),
        rm["img"].unsqueeze(0).cuda(),
    )
    d_rel_l = d_rel_l.cpu()
    calib = robust_affine_depth_calibration(
        d_rel_l,
        tri["uv_i"],
        tri["z_i"],
        space="inverse_depth",
        ransac_iters=128,
        inlier_thresh=0.05,
        min_inliers=8,
    )

    inlier_mask = calib["inlier_mask"].cpu().numpy().astype(bool)
    d_pseudo = calib["d_pseudo"][0, 0].cpu().numpy()
    d_rel_map = d_rel_l[0, 0].cpu().numpy()
    d_rel_min, d_rel_max = float(np.nanmin(d_rel_map)), float(np.nanmax(d_rel_map))
    d_pseudo_min, d_pseudo_max = float(np.nanmin(d_pseudo)), float(np.nanmax(d_pseudo))

    overlay = img_l.copy()
    for pt, is_inlier in zip(tri["uv_i"].cpu().numpy(), inlier_mask):
        color = (48, 180, 72) if is_inlier else (220, 70, 60)
        cv2.circle(overlay, tuple(np.round(pt).astype(int)), 4, color, -1, cv2.LINE_AA)
    put_text_with_outline(
        overlay,
        f"raw_matches={len(matches)} valid={int(tri['valid'].sum())} inliers={calib['num_inliers']}",
        (8, 22),
    )

    def colorize(depth: np.ndarray, label: str) -> np.ndarray:
        d_min = float(np.nanmin(depth))
        d_max = float(np.nanmax(depth))
        if d_max - d_min < 1e-8:
            norm = np.zeros_like(depth)
        else:
            norm = np.clip((depth - d_min) / (d_max - d_min), 0, 1)
        img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        put_text_with_outline(img, f"{label} range=[{d_min:.4f}, {d_max:.4f}]", (8, 22))
        return img

    rel_vis = colorize(d_rel_map, "d_rel")
    pseudo_vis = colorize(d_pseudo, "d_pseudo")
    ratio = d_pseudo / np.maximum(d_rel_map, 1e-6)
    ratio_vis = cv2.applyColorMap(np.clip((ratio - ratio.min()) / max(ratio.max() - ratio.min(), 1e-8) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    put_text_with_outline(
        ratio_vis,
        f"d_pseudo/d_rel range=[{float(ratio.min()):.4f}, {float(ratio.max()):.4f}]",
        (8, 22),
    )

    match_vis = np.concatenate([img_l.copy(), img_r.copy()], axis=1)
    right_offset = np.array([img_l.shape[1], 0], dtype=np.float32)
    valid_indices = np.nonzero(tri["valid"].cpu().numpy())[0]
    tri_uv_l = tri["uv_i"].cpu().numpy()
    tri_uv_r = tri["uv_j"].cpu().numpy()
    for idx, (pt_l, pt_r, is_inlier) in enumerate(zip(tri_uv_l, tri_uv_r, inlier_mask)):
        color = (48, 180, 72) if is_inlier else (220, 70, 60)
        p_l = tuple(np.round(pt_l).astype(int))
        p_r = tuple(np.round(pt_r + right_offset).astype(int))
        cv2.circle(match_vis, p_l, 4, color, -1, cv2.LINE_AA)
        cv2.circle(match_vis, p_r, 4, color, -1, cv2.LINE_AA)
        cv2.line(match_vis, p_l, p_r, color, 1, cv2.LINE_AA)
        if idx < 30:
            put_text_with_outline(match_vis, str(int(valid_indices[idx])), (p_l[0] + 5, p_l[1] - 5), scale=0.42, color=color)
            put_text_with_outline(match_vis, str(int(valid_indices[idx])), (p_r[0] + 5, p_r[1] - 5), scale=0.42, color=color)
    put_text_with_outline(match_vis, "Left view matches", (8, 22))
    put_text_with_outline(match_vis, "Right view matches", (img_l.shape[1] + 8, 22))
    put_text_with_outline(match_vis, "green=inlier red=outlier lines=triangulated pairs", (8, match_vis.shape[0] - 12), scale=0.55)

    scale_bias_header = (
        f"Affine inverse-depth fit: inv_abs_depth = scale * d_rel + bias | "
        f"scale={float(calib['a']):.6f}, bias={float(calib['b']):.6f} | "
        f"d_rel=[{d_rel_min:.4f}, {d_rel_max:.4f}], d_pseudo_abs=[{d_pseudo_min:.4f}, {d_pseudo_max:.4f}]"
    )
    header = np.full((42, max(match_vis.shape[1], overlay.shape[1] * 4), 3), 255, dtype=np.uint8)
    put_text_with_outline(header, scale_bias_header, (8, 27), scale=0.58, color=(30, 30, 30))

    panels = [overlay, rel_vis, pseudo_vis, ratio_vis]
    target_h = overlay.shape[0]
    resized = []
    for panel in panels:
        if panel.shape[0] != target_h:
            new_w = max(1, int(panel.shape[1] * target_h / panel.shape[0]))
            panel = cv2.resize(panel, (new_w, target_h), interpolation=cv2.INTER_LINEAR)
        resized.append(panel)
    lower_row = np.concatenate(resized, axis=1)
    target_w = max(header.shape[1], match_vis.shape[1], lower_row.shape[1])

    def pad_width(image: np.ndarray, width: int) -> np.ndarray:
        if image.shape[1] >= width:
            return image
        pad = width - image.shape[1]
        left = pad // 2
        right = pad - left
        return np.pad(image, ((0, 0), (left, right), (0, 0)), mode="constant", constant_values=255)

    summary_img = np.concatenate(
        [
            pad_width(header, target_w),
            pad_width(match_vis, target_w),
            pad_width(lower_row, target_w),
        ],
        axis=0,
    )

    summary = {
        "sample_name": sample["name"],
        "cam_id_l": sample["cam_id_l"],
        "cam_id_r": sample["cam_id_r"],
        "num_raw_matches": len(matches),
        "num_valid_triangulated": int(tri["valid"].sum().item()),
        "num_inliers": int(calib["num_inliers"]),
        "inlier_ratio": float(calib["inlier_ratio"]),
        "success": bool(calib["success"]),
        "affine_a": float(calib["a"]),
        "affine_b": float(calib["b"]),
        "affine_equation": "inv_abs_depth = affine_a * d_rel + affine_b; d_pseudo_abs = 1 / inv_abs_depth",
        "d_rel_min": d_rel_min,
        "d_rel_max": d_rel_max,
        "d_pseudo_abs_min": d_pseudo_min,
        "d_pseudo_abs_max": d_pseudo_max,
        "d_pseudo_over_d_rel_min": float(ratio.min()),
        "d_pseudo_over_d_rel_max": float(ratio.max()),
    }

    image_path = out_dir / "module_06_real_validation.png"
    json_path = out_dir / "module_06_real_validation.json"
    cv2.imwrite(str(image_path), summary_img[:, :, ::-1])
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()
