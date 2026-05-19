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
from saw_splat.utils.visualization import compose_eval_panels
from vpd_feedgs.config import load_config
from vpd_feedgs.model import build_pag_splat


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
    parser.add_argument("--output", default="insights/artifacts/module_16_training_stages")
    parser.add_argument("--wgs_version", default="deterministic", choices=["deterministic", "learned"])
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
        use_wgs=True,
        wgs_version=args.wgs_version,
        wgs_split_ratio=cfg.wgs.split_ratio,
        wgs_feature_weight=cfg.wgs.feature_weight,
        wgs_depth_weight=cfg.wgs.depth_weight,
    )
    model.eval()
    data = move_data_to_cuda(sample)
    data = model(data, is_train=False)
    data["novel_view"]["img_pred"] = data["novel_view"]["img"].clone()

    height = int(data["novel_view"]["img"].shape[-2])
    width = int(data["novel_view"]["img"].shape[-1])
    panels = compose_eval_panels(data, height=height, width=width)
    image_path = out_dir / f"module_16_wgs_{args.wgs_version}_stage_real.jpg"
    cv2.imwrite(str(image_path), panels["cmp_wgs"][:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    wgs = data["wgs"]
    split_prior = wgs["split_prior"].detach().float().cpu()
    summary = {
        "sample_name": sample["name"],
        "cam_id_l": sample["cam_id_l"],
        "cam_id_r": sample["cam_id_r"],
        "stage": "stage_d_wgs_learned_split" if args.wgs_version == "learned" else "stage_c_wgs_deterministic_split",
        "wgs_version": args.wgs_version,
        "split_ratio_config": float(cfg.wgs.split_ratio),
        "split_ratio_actual": float(wgs["split_ratio_actual"]),
        "parent_count": int(wgs["parent_count"]),
        "child_count": int(wgs["child_count"]),
        "budget_loss": float(wgs["budget_loss"]),
        "p_split_mean": float(wgs["p_split_mean"]),
        "split_prior_min": float(split_prior.min()),
        "split_prior_max": float(split_prior.max()),
        "split_prior_mean": float(split_prior.mean()),
        "has_gaussian_pack": "gaussian_pack" in data["novel_view"],
        "gaussian_pack_count": int(data["novel_view"]["gaussian_pack"]["xyz"].shape[1]),
        "image_path": str(image_path.relative_to(ROOT)),
    }
    json_path = out_dir / f"module_16_wgs_{args.wgs_version}_stage_real.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(image_path)
    print(json_path)


if __name__ == "__main__":
    main()
