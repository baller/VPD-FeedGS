from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.datasets import build_pag_dataset
from saw_splat.bgl.bounded_residual import BGLDeltaSchedule
from saw_splat.losses import anchor_chamfer_distance_loss, compute_total_loss
from saw_splat.sapd.pipeline import SAPDPipeline
from saw_splat.utils.visualization import compose_eval_panels
from vpd_feedgs.config import load_config
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.loss_utils import ssim
from vpd_feedgs.model import build_pag_splat
from vpd_feedgs.rendering import pts2render
from vpd_feedgs.train_recorder import Logger, file_backup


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


class VPDFeedGSTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        pag_cfg = cfg.pagsplat
        method_cfg = getattr(cfg, "method", {})
        use_sapd = bool(getattr(method_cfg, "use_sapd", False))
        sapd_pipeline = None
        if use_sapd:
            sapd_cfg = cfg.sapd
            sapd_pipeline = SAPDPipeline(
                min_matches=sapd_cfg.min_matches,
                min_inliers=sapd_cfg.min_inliers,
                min_inlier_ratio=sapd_cfg.min_inlier_ratio,
                ransac_iters=sapd_cfg.ransac_iters,
                affine_space=sapd_cfg.affine_space,
                inlier_thresh=sapd_cfg.inlier_thresh,
                max_keypoints=getattr(sapd_cfg, "max_keypoints", 2048),
                match_resize=getattr(sapd_cfg, "match_resize", 1024),
                superpoint_detection_threshold=getattr(sapd_cfg, "superpoint_detection_threshold", 0.0005),
                superpoint_nms_radius=getattr(sapd_cfg, "superpoint_nms_radius", 4),
                lightglue_filter_threshold=getattr(sapd_cfg, "lightglue_filter_threshold", 0.1),
                lightglue_depth_confidence=getattr(sapd_cfg, "lightglue_depth_confidence", 0.95),
                lightglue_width_confidence=getattr(sapd_cfg, "lightglue_width_confidence", 0.99),
                device="cuda",
            )
            logging.info("SAPD enabled: online SuperPoint+LightGlue matcher")

        ckpt_for_detect = cfg.restore_ckpt or cfg.stage1_ckpt or None
        self.model = build_pag_splat(
            da3_checkpoint=pag_cfg.da3_checkpoint,
            feat_channels=pag_cfg.feat_channels,
            feat_stride=pag_cfg.feat_stride,
            feat_layer=pag_cfg.feat_layer,
            mlp_hidden=pag_cfg.mlp_hidden,
            enc_dims=list(cfg.model.encoder_dims),
            dec_dims=list(cfg.model.decoder_dims),
            head_ch=cfg.model.parm_head_dim,
            scale_max=pag_cfg.scale_max,
            device="cuda",
            ckpt_path=ckpt_for_detect,
            rgb_encoder_dims=list(cfg.model.rgb_encoder_dims),
            sapd_pipeline=sapd_pipeline,
            use_bgl=bool(getattr(method_cfg, "use_bgl", False)),
            bgl_delta_max=cfg.bgl.delta_max,
            use_wgs=bool(getattr(method_cfg, "use_wgs", False)),
            wgs_version=cfg.wgs.version,
            wgs_split_ratio=cfg.wgs.split_ratio,
            wgs_feature_weight=cfg.wgs.feature_weight,
            wgs_depth_weight=cfg.wgs.depth_weight,
            wgs_rgb_weight=getattr(cfg.wgs, "rgb_weight", 0.0),
            wgs_reprojection_weight=getattr(cfg.wgs, "reprojection_weight", 0.0),
            wgs_gamma_scale_strength=getattr(cfg.wgs, "gamma_scale_strength", 0.25),
            wgs_gamma_opacity_strength=getattr(cfg.wgs, "gamma_opacity_strength", 0.20),
        )
        self.bgl_delta_schedule = BGLDeltaSchedule.from_config(getattr(cfg.bgl, "delta_schedule", None))
        self.wgs_start_step = int(getattr(cfg.wgs, "start_step", 0))

        for name, count in self.model.count_parameters().items():
            logging.info("%s: %s", name, f"{count:,}")

        self.train_set = build_pag_dataset(cfg.dataset, phase="train")
        self.val_set = build_pag_dataset(cfg.dataset, phase="val")
        self.train_loader = DataLoader(
            self.train_set,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
        self.val_loader = DataLoader(
            self.val_set,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        self.train_iterator = iter(self.train_loader)
        self.val_iterator = iter(self.val_loader)
        val_boost = getattr(cfg.dataset, "val_boost", 1)
        self.len_val = max(1, len(self.val_loader) // val_boost)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=cfg.lr,
            weight_decay=cfg.wdecay,
            eps=1e-8,
        )
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.lr,
            total_steps=cfg.num_steps + 200,
            pct_start=0.01,
            cycle_momentum=False,
            anneal_strategy="linear",
        )
        self.scaler = GradScaler(enabled=pag_cfg.mixed_precision)
        self.logger = Logger(self.scheduler, cfg.record)
        self.total_steps = 0

        if cfg.restore_ckpt:
            self.load_ckpt(cfg.restore_ckpt)
        elif cfg.stage1_ckpt:
            self.load_ckpt(cfg.stage1_ckpt, load_optimizer=False, strict=True)

        self.model.train()
        self.model.prior_extractor.da3_net.eval()

    @staticmethod
    def _anchor_chamfer_from_sapd(data: dict) -> torch.Tensor:
        sapd = data.get("sapd")
        if not isinstance(sapd, dict) or sapd.get("source_l") != "sparse_anchor":
            return data["lmain"]["xyz"].new_tensor(0.0)
        tri = sapd.get("triangulation")
        if not isinstance(tri, dict):
            return data["lmain"]["xyz"].new_tensor(0.0)
        uv_l = tri.get("uv_i")
        uv_r = tri.get("uv_j")
        if not isinstance(uv_l, torch.Tensor) or not isinstance(uv_r, torch.Tensor):
            return data["lmain"]["xyz"].new_tensor(0.0)
        inlier_mask = None
        fit_l = sapd.get("fit_l")
        fit_r = sapd.get("fit_r")
        if isinstance(fit_l, dict) and isinstance(fit_l.get("inlier_mask"), torch.Tensor):
            inlier_mask = fit_l["inlier_mask"]
        if isinstance(fit_r, dict) and isinstance(fit_r.get("inlier_mask"), torch.Tensor):
            right_mask = fit_r["inlier_mask"]
            inlier_mask = right_mask if inlier_mask is None else (inlier_mask.bool() & right_mask.bool())
        height = int(data["lmain"]["img"].shape[-2])
        width = int(data["lmain"]["img"].shape[-1])
        return anchor_chamfer_distance_loss(
            data["lmain"]["xyz"],
            data["rmain"]["xyz"],
            uv_l=uv_l,
            uv_r=uv_r,
            height=height,
            width=width,
            inlier_mask=inlier_mask,
        )

    @staticmethod
    def _anchor_depth_from_sapd(data: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        sapd = data.get("sapd")
        if not isinstance(sapd, dict) or sapd.get("source_l") != "sparse_anchor":
            return None
        tri = sapd.get("triangulation")
        if not isinstance(tri, dict):
            return None
        uv_l = tri.get("uv_i")
        z_l = tri.get("z_i")
        if not isinstance(uv_l, torch.Tensor) or not isinstance(z_l, torch.Tensor):
            return None

        valid = torch.isfinite(uv_l).all(dim=1) & torch.isfinite(z_l) & (z_l > 1e-6)
        fit_l = sapd.get("fit_l")
        if isinstance(fit_l, dict) and isinstance(fit_l.get("inlier_mask"), torch.Tensor):
            inliers = fit_l["inlier_mask"].to(device=valid.device, dtype=torch.bool)
            if inliers.numel() == valid.numel():
                valid = valid & inliers
        if not bool(valid.any()):
            return None
        return data["final_depth_l"], uv_l[valid], z_l[valid]

    @staticmethod
    def _reprojection_depth_from_data(
        data: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        required = ["final_depth_l", "final_depth_r", "lmain", "rmain"]
        if any(key not in data for key in required):
            return None
        lm = data["lmain"]
        rm = data["rmain"]
        if any(key not in lm for key in ["intr", "extr"]) or any(key not in rm for key in ["intr", "extr"]):
            return None
        return (
            data["final_depth_l"],
            data["final_depth_r"],
            lm["intr"],
            lm["extr"],
            rm["intr"],
            rm["extr"],
        )

    def _apply_step_schedules(self, step: int) -> None:
        if self.bgl_delta_schedule is not None and hasattr(self.model, "bgl_lifting"):
            self.model.bgl_lifting.set_delta_max(self.bgl_delta_schedule.value_at(step))
        if hasattr(self.model, "set_wgs_runtime_enabled"):
            self.model.set_wgs_runtime_enabled(step >= self.wgs_start_step)

    def fetch_data(self, phase: str) -> dict:
        if phase == "train":
            try:
                data = next(self.train_iterator)
            except StopIteration:
                self.train_iterator = iter(self.train_loader)
                data = next(self.train_iterator)
        else:
            try:
                data = next(self.val_iterator)
            except StopIteration:
                self.val_iterator = iter(self.val_loader)
                data = next(self.val_iterator)
        return move_data_to_cuda(data)

    def train(self) -> None:
        pag_cfg = self.cfg.pagsplat
        loss_cfg = self.cfg.loss
        bg = self.cfg.dataset.bg_color

        for _ in tqdm(range(self.total_steps, self.cfg.num_steps)):
            self.optimizer.zero_grad()
            step_for_schedule = self.total_steps
            self._apply_step_schedules(step_for_schedule)
            data = self.fetch_data("train")

            with torch.autocast(device_type="cuda", enabled=pag_cfg.mixed_precision):
                data = self.model(data, is_train=True)
                data = pts2render(data, bg_color=bg)
                render_novel = data["novel_view"]["img_pred"]
                gt_novel = data["novel_view"]["img"]
                lchamfer = self._anchor_chamfer_from_sapd(data)
                anchor_depth = self._anchor_depth_from_sapd(data)
                reprojection_depth = self._reprojection_depth_from_data(data)
                loss, loss_metrics = compute_total_loss(
                    render_novel,
                    gt_novel,
                    scale_regular=data["novel_view"].get("scale_regular"),
                    opacity_regular=None,
                    delta=data.get("bgl", {}).get("delta_l"),
                    anchor_depth=anchor_depth,
                    reprojection_depth=reprojection_depth,
                    chamfer=lchamfer,
                    rgb_l1=loss_cfg.rgb_l1,
                    rgb_ssim=loss_cfg.rgb_ssim,
                    delta_weight=loss_cfg.delta_reg,
                    anchor_weight=loss_cfg.anchor_depth,
                    reprojection_weight=loss_cfg.reprojection_depth,
                    scale_weight=loss_cfg.scale_reg,
                    opacity_weight=loss_cfg.opacity_reg,
                    chamfer_weight=loss_cfg.chamfer,
                )
                wgs_gamma_loss = loss.new_tensor(0.0)
                if "wgs" in data and "gamma_sparsity" in data["wgs"]:
                    gamma_sparsity = data["wgs"]["gamma_sparsity"]
                    gamma_scale_reg = data["wgs"].get("gamma_scale_reg", loss.new_tensor(0.0))
                    wgs_gamma_loss = gamma_sparsity + gamma_scale_reg
                    loss = loss + float(getattr(loss_cfg, "wgs_gamma", 0.0)) * wgs_gamma_loss
                loss_metrics["loss/wgs_gamma"] = float(wgs_gamma_loss.detach())

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            self.scaler.step(self.optimizer)
            if self.scheduler.last_epoch < self.cfg.num_steps + 99:
                self.scheduler.step()
            self.scaler.update()

            self.logger.push({
                "loss/rgb": loss_metrics["loss/rgb"],
                "loss/l1": loss_metrics["loss/l1"],
                "loss/ssim": loss_metrics["loss/ssim"],
                "loss/delta_reg": loss_metrics["loss/delta_reg"],
                "loss/anchor_depth": loss_metrics["loss/anchor_depth"],
                "loss/reprojection_depth": loss_metrics["loss/reprojection_depth"],
                "loss/scale": loss_metrics["loss/scale"],
                "loss/opacity": loss_metrics["loss/opacity"],
                "loss/chamfer": loss_metrics["loss/chamfer"],
                "loss/wgs_gamma": loss_metrics["loss/wgs_gamma"],
            })

            current_step = self.total_steps + 1

            if current_step % self.cfg.record.loss_freq == 0:
                self.logger.writer.add_scalar(
                    "lr", self.optimizer.param_groups[0]["lr"], current_step
                )
                if "sapd" in data:
                    self.logger.writer.add_scalar(
                        "sapd/match_count",
                        data["sapd"].get("match_count", 0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/valid_tri_count",
                        data["sapd"].get("valid_tri_count", 0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/keypoint_count_l",
                        data["sapd"].get("keypoint_count_l", 0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/keypoint_count_r",
                        data["sapd"].get("keypoint_count_r", 0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/match_ms",
                        data["sapd"].get("match_ms", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/triangulation_ms",
                        data["sapd"].get("triangulation_ms", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/calibration_ms",
                        data["sapd"].get("calibration_ms", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/total_ms",
                        data["sapd"].get("total_ms", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "sapd/inlier_ratio",
                        data["sapd"].get("mean_inlier_ratio", 0.0),
                        current_step,
                    )
                if "bgl" in data:
                    self.logger.writer.add_scalar(
                        "bgl/delta_max",
                        float(data["bgl"].get("delta_max") or 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "bgl/delta_abs_max",
                        data["bgl"]["delta_l"].detach().abs().max().item(),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "bgl/ratio_min",
                        data["bgl"]["ratio_l"].detach().min().item(),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "bgl/ratio_max",
                        data["bgl"]["ratio_l"].detach().max().item(),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "bgl/tanh_saturation_ratio",
                        float(
                            data["bgl"].get("tanh_saturation_ratio", 0.0).detach().cpu()
                            if isinstance(data["bgl"].get("tanh_saturation_ratio", 0.0), torch.Tensor)
                            else data["bgl"].get("tanh_saturation_ratio", 0.0)
                        ),
                        current_step,
                    )
                if "wgs" in data:
                    self.logger.writer.add_scalar(
                        "wgs/child_count",
                        data["wgs"].get("child_count", 0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "wgs/split_ratio_actual",
                        data["wgs"].get("split_ratio_actual", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "wgs/budget_loss",
                        data["wgs"].get("budget_loss", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "wgs/p_split_mean",
                        data["wgs"].get("p_split_mean", 0.0),
                        current_step,
                    )
                    self.logger.writer.add_scalar(
                        "wgs/gamma_mean",
                        data["wgs"].get("gamma_mean", 0.0),
                        current_step,
                    )
            if current_step % self.cfg.record.eval_freq == 0:
                self.total_steps = current_step
                self.run_eval()
            if current_step % self.cfg.record.save_iter == 0:
                self.save_ckpt(Path(self.cfg.record.ckpt_path) / f"iter{current_step}.pth")

            self.total_steps = current_step

        self.logger.close()
        self.save_ckpt(Path(self.cfg.record.ckpt_path) / f"{self.cfg.name}_final.pth")

    @torch.no_grad()
    def run_eval(self) -> None:
        logging.info("[step %d] running eval ...", self.total_steps)
        torch.cuda.empty_cache()
        self.model.eval()
        self.model.prior_extractor.da3_net.eval()
        psnr_list, ssim_list = [], []
        bg = self.cfg.dataset.bg_color
        saved_datasets: set[str] = set()

        for _ in range(self.len_val):
            data = self.fetch_data("val")
            self._apply_step_schedules(self.total_steps)
            data = self.model(data, is_train=False)
            data = pts2render(data, bg_color=bg)
            render_novel = data["novel_view"]["img_pred"]
            gt_novel = data["novel_view"]["img"]

            psnr_list.append(psnr(render_novel, gt_novel).mean().item())
            ssim_list.append(ssim(render_novel, gt_novel).item())

            sample_name = data["novel_view"].get("sample_name", [""])[0]
            sample_name = sample_name if isinstance(sample_name, str) else str(sample_name)
            dataset_tag = self._dataset_tag_from_sample(sample_name)
            if dataset_tag not in saved_datasets:
                saved_datasets.add(dataset_tag)
                self._save_eval_visuals(
                    render_novel,
                    gt_novel,
                    data,
                    cover_mask=None,
                    dataset_tag=dataset_tag,
                )

        val_psnr = float(np.mean(psnr_list))
        val_ssim = float(np.mean(ssim_list))
        logging.info(
            "[step %d] Val PSNR=%.4f SSIM=%.4f",
            self.total_steps,
            val_psnr,
            val_ssim,
        )
        self.logger.write_dict(
            {"val_psnr": val_psnr, "val_ssim": val_ssim},
            write_step=self.total_steps,
        )
        self.model.train()
        self.model.prior_extractor.da3_net.eval()
        torch.cuda.empty_cache()

    @staticmethod
    def _dataset_tag_from_sample(sample_name: str) -> str:
        parts = sample_name.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0]
        return sample_name

    @staticmethod
    def _img_tensor_to_np(tensor: torch.Tensor) -> np.ndarray:
        """(B,3,H,W) in [0,1] to RGB uint8."""
        image = tensor[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return (image * 255).astype(np.uint8)

    @staticmethod
    def _depth_to_color(depth: torch.Tensor, label: str = "") -> np.ndarray:
        import cv2
        import matplotlib.cm as cm

        d = depth[0] if depth.dim() == 4 else depth
        d = d[0].float().detach().cpu().numpy()
        d_min, d_max = float(d.min()), float(d.max())
        if d_max - d_min < 1e-6:
            d_norm = np.zeros_like(d)
        else:
            d_norm = (d - d_min) / (d_max - d_min)
        image = (cm.inferno(d_norm)[:, :, :3] * 255).astype(np.uint8)
        text = f"{label} {d_min:.2f}~{d_max:.2f}m".strip()
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        return image

    @staticmethod
    def _diff_to_color(diff: torch.Tensor, label: str = "") -> np.ndarray:
        import cv2
        import matplotlib.cm as cm

        if diff.dim() == 4:
            d = diff[0, 0].float().abs().detach().cpu().numpy()
        elif diff.dim() == 3:
            d = diff[0].float().abs().detach().cpu().numpy()
        else:
            d = diff.float().abs().detach().cpu().numpy()
        d_max = float(d.max())
        d_norm = np.clip(d / (d_max + 1e-6), 0, 1)
        image = (cm.hot(d_norm)[:, :, :3] * 255).astype(np.uint8)
        text = f"{label} max {d_max:.3f}".strip()
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        return image

    @staticmethod
    def _mask_to_color(mask: torch.Tensor) -> np.ndarray:
        if mask.dim() == 4:
            m = mask[0, 0].float().detach().cpu().numpy()
        elif mask.dim() == 3:
            m = mask[0].float().detach().cpu().numpy()
        else:
            m = mask.float().detach().cpu().numpy()
        gray = (m * 255).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    @staticmethod
    def _opacity_to_color(opacity_map: torch.Tensor, height: int, width: int) -> np.ndarray:
        import matplotlib.cm as cm

        if opacity_map.dim() == 4:
            o = opacity_map[0, 0].float().detach().cpu().numpy()
        else:
            o = opacity_map[0, :, 0].float().detach().cpu().numpy().reshape(height, width)
        return (cm.viridis(o)[:, :, :3] * 255).astype(np.uint8)

    @staticmethod
    def _pts_scatter(
        xyz: torch.Tensor,
        height: int,
        width: int,
        title: str,
        max_pts: int = 100_000,
    ) -> np.ndarray:
        import io
        import cv2
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.cm as cm
        import matplotlib.pyplot as plt

        pts = xyz[0].float().detach().cpu().numpy()
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 10:
            return np.ones((height, width, 3), dtype=np.uint8) * 255

        z_lo, z_hi = np.percentile(pts[:, 2], [2, 98])
        colors = cm.turbo(np.clip((pts[:, 2] - z_lo) / (z_hi - z_lo + 1e-8), 0, 1))[:, :3]

        x_lo, x_hi = np.percentile(pts[:, 0], [1, 99])
        y_lo, y_hi = np.percentile(pts[:, 1], [1, 99])
        in_range = (
            (pts[:, 0] >= x_lo)
            & (pts[:, 0] <= x_hi)
            & (pts[:, 1] >= y_lo)
            & (pts[:, 1] <= y_hi)
        )
        pts = pts[in_range]
        colors = colors[in_range]
        if len(pts) > max_pts:
            indices = np.random.choice(len(pts), max_pts, replace=False)
            pts = pts[indices]
            colors = colors[indices]

        dpi = 150
        fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        point_size = min(max(1.5, height * width * 0.35 / max(len(pts), 1)), 8.0)
        ax.scatter(pts[:, 0], pts[:, 1], c=colors, s=point_size, alpha=0.7, linewidths=0, rasterized=True)
        ax.set_title(f"{title} ({len(xyz[0]):,} pts)", fontsize=8, color="#222222")
        ax.set_aspect("equal")
        ax.axis("off")
        fig.tight_layout(pad=0.1)

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        buffer.seek(0)
        image_bgr = cv2.imdecode(np.frombuffer(buffer.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        return image_bgr[:, :, ::-1]

    @staticmethod
    def _labeled(image: np.ndarray, text: str) -> np.ndarray:
        import cv2

        if not text:
            return image
        out = image.copy()
        y = max(22, out.shape[0] - 8)
        cv2.putText(out, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def _save_eval_visuals(
        self,
        render_novel: torch.Tensor,
        gt_novel: torch.Tensor,
        data: dict,
        cover_mask: torch.Tensor | None = None,
        dataset_tag: str = "",
    ) -> None:
        import cv2

        step = self.total_steps
        step_dir = Path(self.cfg.record.show_path) / f"{step:06d}"
        subdir = step_dir / dataset_tag if dataset_tag else step_dir
        subdir.mkdir(exist_ok=True, parents=True)

        height = int(render_novel.shape[-2])
        width = int(render_novel.shape[-1])
        panels = compose_eval_panels(data, height=height, width=width)
        for name, image in panels.items():
            cv2.imwrite(str(subdir / f"{name}.jpg"), image[:, :, ::-1])

        # Keep the original 0517 baseline outputs.
        def resize_h(image: np.ndarray, target_h: int) -> np.ndarray:
            if image.shape[0] == target_h:
                return image
            target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
            return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        def save_cmp(name: str, *panels_np: np.ndarray) -> None:
            combined = np.concatenate([resize_h(panel, height) for panel in panels_np], axis=1)
            cv2.imwrite(str(subdir / name), combined[:, :, ::-1])

        render_np = self._img_tensor_to_np(render_novel)
        gt_np = self._img_tensor_to_np(gt_novel)
        diff_np = self._diff_to_color(render_novel - gt_novel, label="Diff")
        img_l_vis = self._img_tensor_to_np(data["lmain"]["img"] * 0.5 + 0.5)
        img_r_vis = self._img_tensor_to_np(data["rmain"]["img"] * 0.5 + 0.5)
        cam_id_l = data.get("cam_id_l", "L")
        cam_id_r = data.get("cam_id_r", "R")
        cam_id_n = data.get("cam_id_n", "N")
        save_cmp("cmp_render.jpg", self._labeled(img_l_vis, f"Input #{cam_id_l}"), self._labeled(img_r_vis, f"Input #{cam_id_r}"), self._labeled(render_np, f"Render #{cam_id_n}"), self._labeled(gt_np, f"GT #{cam_id_n}"), self._labeled(diff_np, ""))

        bg = torch.tensor(self.cfg.dataset.bg_color, device=render_novel.device).view(1, 3, 1, 1)
        cover_mask = ((render_novel - bg).abs().sum(dim=1, keepdim=True) > 1e-3).float()
        white_bg = torch.ones_like(render_novel)
        render_masked = render_novel * cover_mask + white_bg * (1 - cover_mask)
        gt_masked = gt_novel * cover_mask + white_bg * (1 - cover_mask)
        save_cmp(
            "cmp_psnr.jpg",
            self._labeled(self._img_tensor_to_np(render_masked), "Render(masked)"),
            self._labeled(self._img_tensor_to_np(gt_masked), "GT(masked)"),
            self._labeled(self._diff_to_color((render_novel - gt_novel) * cover_mask, label="Diff(masked)"), "Diff(masked)"),
            self._labeled(self._mask_to_color(cover_mask), f"Coverage {cover_mask.mean().item() * 100:.1f}%"),
        )
        save_cmp("cmp_color.jpg", self._labeled(img_l_vis, "Img_L(ref)"), self._labeled(img_l_vis, "Img_L"), self._labeled(img_r_vis, "Img_R"))
        save_cmp(
            "cmp_depth_l.jpg",
            self._depth_to_color(data["metric_depth_l"], label=f"Metric_L logS={float(data['log_scale_l'][0].detach().cpu()):.3f}"),
            self._depth_to_color(data["final_depth_l"], label="Final_L"),
            self._diff_to_color(data["final_depth_l"] - data["metric_depth_l"], label="Delta_L"),
        )
        save_cmp(
            "cmp_depth_r.jpg",
            self._depth_to_color(data["metric_depth_r"], label=f"Metric_R logS={float(data['log_scale_r'][0].detach().cpu()):.3f}"),
            self._depth_to_color(data["final_depth_r"], label="Final_R"),
            self._diff_to_color(data["final_depth_r"] - data["metric_depth_r"], label="Delta_R"),
        )
        save_cmp("cmp_depth_lr.jpg", self._depth_to_color(data["metric_depth_l"], label="Metric_L"), self._depth_to_color(data["metric_depth_r"], label="Metric_R"))
        save_cmp("cmp_geom.jpg", self._labeled(self._mask_to_color(data["lmain"]["pts_valid"][0].view(height, width)), "PtsValid"), self._labeled(self._opacity_to_color(data["lmain"]["opacity_maps"], height, width), "Opacity_L"))
        xyz_merged = torch.cat([data["lmain"]["xyz"], data["rmain"]["xyz"]], dim=1)
        save_cmp(
            "cmp_pts.jpg",
            self._pts_scatter(data["lmain"]["xyz"], height, width, "Left Point Cloud"),
            self._pts_scatter(data["rmain"]["xyz"], height, width, "Right Point Cloud"),
            self._pts_scatter(xyz_merged, height, width, "Merged Point Cloud"),
        )
        if "wgs" in data:
            wgs = data["wgs"]
            split_prior = wgs.get("split_prior")
            split_mask = wgs.get("split_mask", wgs.get("gamma"))
            child_opacity = wgs.get("child_opacity", data["lmain"]["opacity_maps"])
            child_scale = wgs.get("child_scale", data["lmain"]["scale_maps"])
            if split_prior is not None:
                split_prior_np = self._depth_to_color(split_prior, label="Split Prior")
            else:
                split_prior_np = np.ones((height, width, 3), dtype=np.uint8) * 255
            if isinstance(split_mask, torch.Tensor):
                split_mask_np = self._mask_to_color(split_mask.view(1, 1, height, width))
            else:
                split_mask_np = np.ones((height, width, 3), dtype=np.uint8) * 255
            reproj_np = self._diff_to_color(
                wgs.get("reprojection_residual", torch.zeros(1, 1, height, width, device=render_novel.device)),
                label="Reproj",
            )
            save_cmp(
                "cmp_wgs.jpg",
                self._labeled(split_prior_np, "Split Prior"),
                self._labeled(split_mask_np, f"Gamma/Mask {wgs.get('gamma_mean', wgs.get('split_ratio_actual', 0.0)):.3f}"),
                self._labeled(reproj_np, "Reprojection Residual"),
                self._labeled(self._opacity_to_color(child_opacity, height, width), "Child Opacity"),
                self._labeled(self._depth_to_color(child_scale[:, :1], label="Child Scale"), "Child Scale"),
            )

        tag_safe = dataset_tag.replace("/", "_") if dataset_tag else "default"
        quick_path = step_dir / f"overview_{tag_safe}.jpg"
        cv2.imwrite(str(quick_path), panels["overview"][:, :, ::-1])

    def load_ckpt(
        self,
        load_path: str,
        load_optimizer: bool = True,
        strict: bool = True,
    ) -> None:
        ckpt = torch.load(load_path, map_location="cuda", weights_only=False)
        missing, unexpected = self.model.load_state_dict(ckpt["network"], strict=strict)
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        if load_optimizer and "optimizer" in ckpt:
            self.total_steps = ckpt.get("total_steps", 0) + 1
            self.logger.total_steps = self.total_steps
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            if "scaler" in ckpt:
                self.scaler.load_state_dict(ckpt["scaler"])

    def save_ckpt(self, save_path: Path) -> None:
        save_path.parent.mkdir(exist_ok=True, parents=True)
        payload = {
            "total_steps": self.total_steps,
            "exp_name": self.cfg.exp_name,
            "network": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        torch.save(payload, save_path)
        torch.save(payload, save_path.parent / "latest.pth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VPD-FeedGS training")
    parser.add_argument("--config", default="config/vpd_feedgs.yaml")
    parser.add_argument("--restore_ckpt", default=None)
    parser.add_argument("--exp_name", default=None)
    parser.add_argument("--da3_checkpoint", default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--use_sapd", action="store_true", help="Enable SAPD pseudo-depth path.")
    parser.add_argument("--use_bgl", action="store_true", help="Enable bounded Gaussian lifting residual.")
    parser.add_argument("--use_wgs", action="store_true", help="Enable WGS parent+child Gaussian path.")
    parser.add_argument("--wgs_version", default=None, choices=["deterministic", "learned", "soft"])
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    )
    args = parse_args()
    cfg = load_config(args.config)
    if args.da3_checkpoint:
        cfg.pagsplat.da3_checkpoint = args.da3_checkpoint
    elif not getattr(cfg.pagsplat, "da3_checkpoint", None):
        cfg.pagsplat.da3_checkpoint = "/data/sifang/.cache/huggingface/hub/models--depth-anything--DA3-SMALL/snapshots/e08cab65ca0ec38e7826075418411ab90cab4da3"
    if args.num_steps is not None:
        cfg.num_steps = args.num_steps
    if args.restore_ckpt:
        cfg.restore_ckpt = args.restore_ckpt
    if args.use_sapd:
        cfg.method.use_sapd = True
    if args.use_bgl:
        cfg.method.use_bgl = True
    if args.use_wgs:
        cfg.method.use_wgs = True
    if args.wgs_version is not None:
        cfg.wgs.version = args.wgs_version

    today = datetime.today()
    exp_name = args.exp_name or f"{cfg.name}_{today.month:02d}{today.day:02d}"
    cfg.exp_name = exp_name
    cfg.record.ckpt_path = f"experiments/{exp_name}/ckpt"
    cfg.record.show_path = f"experiments/{exp_name}/show"
    cfg.record.logs_path = f"experiments/{exp_name}/logs"
    cfg.record.file_path = f"experiments/{exp_name}/file"

    for path in [
        cfg.record.ckpt_path,
        cfg.record.show_path,
        cfg.record.logs_path,
        cfg.record.file_path,
    ]:
        Path(path).mkdir(exist_ok=True, parents=True)

    file_backup(cfg.record.file_path, cfg, train_script=__file__)

    torch.manual_seed(1314)
    np.random.seed(1314)

    if getattr(cfg.method, "name", "") == "da3_direct":
        from da3_direct.trainer import DA3DirectTrainer

        trainer = DA3DirectTrainer(cfg)
    elif getattr(cfg.method, "name", "") == "ffs_cags":
        from ffs_cags.trainer import FFSCAGSTrainer

        trainer = FFSCAGSTrainer(cfg)
    elif getattr(cfg.method, "name", "") == "pag_splat_0307":
        from pag_splat_0307.trainer import PAGSplat0307Trainer
        if not hasattr(cfg, "wgs"):
            cfg.wgs = {
                "version": "deterministic",
                "split_ratio": 0.15,
                "feature_weight": 0.4,
                "depth_weight": 0.3,
                "reprojection_weight": 0.3,
                "child_uv_radius": 0.5,
                "child_log_depth_delta": 0.05,
                "child_opacity_scale": 0.5,
                "budget_weight": 0.01,
                "learned_start_step": 2000,
                "learned_ramp_steps": 3000,
                "budget_warmup_steps": 3000,
            }

        trainer = PAGSplat0307Trainer(cfg)
    else:
        trainer = VPDFeedGSTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
