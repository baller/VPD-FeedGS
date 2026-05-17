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
from vpd_feedgs.config import load_config
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.loss_utils import l1_loss, ssim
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


def chamfer_distance_loss(
    xyz1: torch.Tensor,
    xyz2: torch.Tensor,
    valid1: torch.Tensor | None = None,
    valid2: torch.Tensor | None = None,
    n_samples: int = 5000,
    chunk: int = 512,
) -> torch.Tensor:
    losses = []
    for batch_idx in range(xyz1.shape[0]):
        pts1 = xyz1[batch_idx]
        pts2 = xyz2[batch_idx]

        if valid1 is not None:
            pts1 = pts1[valid1[batch_idx].bool()]
        if valid2 is not None:
            pts2 = pts2[valid2[batch_idx].bool()]

        if pts1.shape[0] < 2 or pts2.shape[0] < 2:
            continue

        n1 = min(n_samples, pts1.shape[0])
        n2 = min(n_samples, pts2.shape[0])
        p1 = pts1[torch.randperm(pts1.shape[0], device=pts1.device)[:n1]].unsqueeze(0)
        p2 = pts2[torch.randperm(pts2.shape[0], device=pts2.device)[:n2]].unsqueeze(0)

        min_sq_12 = []
        for i in range(0, n1, chunk):
            sub = p1[:, i:i + chunk]
            d2 = ((sub.unsqueeze(2) - p2.unsqueeze(1)) ** 2).sum(-1)
            min_sq_12.append(d2.min(dim=2).values)

        min_sq_21 = []
        for j in range(0, n2, chunk):
            sub = p2[:, j:j + chunk]
            d2 = ((sub.unsqueeze(2) - p1.unsqueeze(1)) ** 2).sum(-1)
            min_sq_21.append(d2.min(dim=2).values)

        cd_12 = torch.cat(min_sq_12, dim=1).mean()
        cd_21 = torch.cat(min_sq_21, dim=1).mean()
        losses.append((cd_12 + cd_21) * 0.5)

    if not losses:
        return xyz1.new_tensor(0.0)
    return torch.stack(losses).mean()


class VPDFeedGSTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        pag_cfg = cfg.pagsplat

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
        )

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
        bg = self.cfg.dataset.bg_color

        for _ in tqdm(range(self.total_steps, self.cfg.num_steps)):
            self.optimizer.zero_grad()
            data = self.fetch_data("train")

            with torch.autocast(device_type="cuda", enabled=pag_cfg.mixed_precision):
                data = self.model(data, is_train=True)
                data = pts2render(data, bg_color=bg)
                render_novel = data["novel_view"]["img_pred"]
                gt_novel = data["novel_view"]["img"]

                ll1 = l1_loss(render_novel, gt_novel)
                lssim = 1.0 - ssim(render_novel, gt_novel)
                lscale = data["novel_view"]["scale_regular"]
                lchamfer = chamfer_distance_loss(
                    data["lmain"]["xyz"],
                    data["rmain"]["xyz"],
                    valid1=data["lmain"]["pts_valid"],
                    valid2=data["rmain"]["pts_valid"],
                    n_samples=pag_cfg.chamfer_samples,
                )
                loss = (
                    0.8 * ll1
                    + 0.2 * lssim
                    + pag_cfg.loss_scale * lscale
                    + pag_cfg.loss_chamfer * lchamfer
                )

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
                "l1": ll1.item(),
                "ssim": lssim.item(),
                "scale": lscale.item(),
                "chamfer": lchamfer.item(),
            })

            current_step = self.total_steps + 1

            if current_step % self.cfg.record.loss_freq == 0:
                self.logger.writer.add_scalar(
                    "lr", self.optimizer.param_groups[0]["lr"], current_step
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
        lm = data["lmain"]
        rm = data["rmain"]

        def resize_h(image: np.ndarray, target_h: int) -> np.ndarray:
            if image.shape[0] == target_h:
                return image
            target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
            return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        def save(name: str, image: np.ndarray) -> None:
            out = image
            if out.shape[:2] != (height, width):
                out = cv2.resize(out, (width, height), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(str(subdir / name), out[:, :, ::-1])

        def save_cmp(name: str, *panels: np.ndarray) -> None:
            combined = np.concatenate([resize_h(panel, height) for panel in panels], axis=1)
            cv2.imwrite(str(subdir / name), combined[:, :, ::-1])

        render_np = self._img_tensor_to_np(render_novel)
        gt_np = self._img_tensor_to_np(gt_novel)
        diff_np = self._diff_to_color(render_novel - gt_novel, label="Diff")
        img_l_vis = self._img_tensor_to_np(lm["img"] * 0.5 + 0.5)
        img_r_vis = self._img_tensor_to_np(rm["img"] * 0.5 + 0.5)
        save("render.jpg", render_np)
        save("gt.jpg", gt_np)

        def _cam_id(key, default):
            value = data.get(key, default)
            if isinstance(value, torch.Tensor):
                return value.item()
            if isinstance(value, (list, tuple)):
                return value[0] if value else default
            return value

        cam_id_l = _cam_id("cam_id_l", "L")
        cam_id_r = _cam_id("cam_id_r", "R")
        cam_id_n = _cam_id("cam_id_n", "N")

        row_top = np.concatenate([
            self._labeled(img_l_vis, f"Input #{cam_id_l}"),
            self._labeled(img_r_vis, f"Input #{cam_id_r}"),
        ], axis=1)
        row_bot = np.concatenate([
            self._labeled(render_np, f"Render #{cam_id_n}"),
            self._labeled(gt_np, f"GT #{cam_id_n}"),
            self._labeled(diff_np, ""),
        ], axis=1)

        target_w = max(row_top.shape[1], row_bot.shape[1])

        def pad_width(image: np.ndarray, target: int) -> np.ndarray:
            pad = target - image.shape[1]
            if pad <= 0:
                return image
            left = pad // 2
            right = pad - left
            return np.pad(
                image,
                ((0, 0), (left, right), (0, 0)),
                mode="constant",
                constant_values=255,
            )

        cmp_render = np.concatenate(
            [pad_width(row_top, target_w), pad_width(row_bot, target_w)], axis=0
        )
        cv2.imwrite(str(subdir / "cmp_render.jpg"), cmp_render[:, :, ::-1])

        if cover_mask is None:
            bg = torch.tensor(self.cfg.dataset.bg_color, device=render_novel.device).view(1, 3, 1, 1)
            cover_mask = (render_novel - bg).abs().sum(dim=1, keepdim=True) > 1e-3
        mask_float = cover_mask.float()
        white_bg = torch.ones_like(render_novel)
        render_masked = render_novel * mask_float + white_bg * (1 - mask_float)
        gt_masked = gt_novel * mask_float + white_bg * (1 - mask_float)
        mask_np = self._mask_to_color(mask_float)
        render_masked_np = self._img_tensor_to_np(render_masked)
        gt_masked_np = self._img_tensor_to_np(gt_masked)
        diff_masked_np = self._diff_to_color((render_novel - gt_novel) * mask_float, label="Diff(masked)")
        save_cmp(
            "cmp_psnr.jpg",
            self._labeled(render_masked_np, "Render(masked)"),
            self._labeled(gt_masked_np, "GT(masked)"),
            self._labeled(diff_masked_np, "Diff(masked)"),
            self._labeled(mask_np, f"Coverage {mask_float.mean().item() * 100:.1f}%"),
        )

        img_l_np = self._img_tensor_to_np(lm["img"] * 0.5 + 0.5)
        img_r_np = self._img_tensor_to_np(rm["img"] * 0.5 + 0.5)
        save_cmp(
            "cmp_color.jpg",
            self._labeled(img_l_np, "Img_L(ref)"),
            self._labeled(img_l_np, "Img_L"),
            self._labeled(img_r_np, "Img_R"),
        )

        log_s_l = float(data["log_scale_l"][0].detach().cpu())
        log_s_r = float(data["log_scale_r"][0].detach().cpu())
        d_metric_l = self._depth_to_color(data["metric_depth_l"], label=f"Metric_L logS={log_s_l:.3f}")
        d_metric_r = self._depth_to_color(data["metric_depth_r"], label=f"Metric_R logS={log_s_r:.3f}")
        d_final_l = self._depth_to_color(data["final_depth_l"], label="Final_L")
        d_final_r = self._depth_to_color(data["final_depth_r"], label="Final_R")
        d_delta_l = self._diff_to_color(data["final_depth_l"] - data["metric_depth_l"], label="Delta_L")
        d_delta_r = self._diff_to_color(data["final_depth_r"] - data["metric_depth_r"], label="Delta_R")
        save_cmp("cmp_depth_l.jpg", d_metric_l, d_final_l, d_delta_l)
        save_cmp("cmp_depth_r.jpg", d_metric_r, d_final_r, d_delta_r)
        save_cmp("cmp_depth_lr.jpg", d_metric_l, d_metric_r)

        valid_l = self._mask_to_color(lm["pts_valid"][0].view(height, width))
        opacity_l = self._opacity_to_color(lm["opacity_maps"], height, width)
        save_cmp("cmp_geom.jpg", self._labeled(valid_l, "PtsValid"), self._labeled(opacity_l, "Opacity_L"))

        xyz_merged = torch.cat([lm["xyz"], rm["xyz"]], dim=1)
        pts_l = self._pts_scatter(lm["xyz"], height, width, "Left Point Cloud")
        pts_r = self._pts_scatter(rm["xyz"], height, width, "Right Point Cloud")
        pts_m = self._pts_scatter(xyz_merged, height, width, "Merged Point Cloud")
        save_cmp("cmp_pts.jpg", pts_l, pts_r, pts_m)

        tag_safe = dataset_tag.replace("/", "_") if dataset_tag else "default"
        quick_path = step_dir / f"overview_{tag_safe}.jpg"
        cv2.imwrite(str(quick_path), np.concatenate([render_np, gt_np], axis=1)[:, :, ::-1])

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
    if args.num_steps is not None:
        cfg.num_steps = args.num_steps
    if args.restore_ckpt:
        cfg.restore_ckpt = args.restore_ckpt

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

    trainer = VPDFeedGSTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
