from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from pag_splat_0307.dataset import StereoHumanDataset
from pag_splat_0307.render import move_data_to_cuda, pag_pts2render
from vpd_feedgs.image_utils import psnr
from vpd_feedgs.loss_utils import l1_loss, ssim
from vpd_feedgs.train_recorder import Logger

from .model import build_da3_direct


class DA3DirectTrainer:
    """Minimal trainer for direct DA3-depth Gaussian rendering."""

    def __init__(self, cfg):
        self.cfg = cfg
        c = cfg.da3_direct
        self.model = build_da3_direct(
            da3_checkpoint=cfg.pagsplat.da3_checkpoint,
            feat_channels=int(c.feat_channels),
            feat_stride=int(c.feat_stride),
            feat_layer=int(c.feat_layer),
            head_dim=int(c.head_dim),
            scale_max=float(c.scale_max),
            device="cuda",
        )
        for name, count in self.model.count_parameters().items():
            logging.info("[DA3Direct] %s: %s", name, f"{count:,}")

        self.train_set = StereoHumanDataset(cfg.dataset, phase="train")
        self.train_loader = DataLoader(
            self.train_set,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=int(getattr(c, "num_workers", 4)),
            pin_memory=True,
        )
        self.train_iterator = iter(self.train_loader)

        self.val_set = StereoHumanDataset(cfg.dataset, phase="val")
        self.val_loader = DataLoader(
            self.val_set,
            batch_size=1,
            shuffle=False,
            num_workers=int(getattr(c, "num_workers", 4)),
            pin_memory=True,
        )
        self.val_iterator = iter(self.val_loader)
        self.len_val = max(1, len(self.val_loader) // int(getattr(self.val_set, "val_boost", 1)))

        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.wdecay, eps=1e-8)
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=cfg.lr,
            total_steps=cfg.num_steps + 100,
            pct_start=0.01,
            cycle_momentum=False,
            anneal_strategy="linear",
        )
        self.scaler = GradScaler(enabled=bool(getattr(c, "mixed_precision", False)))
        self.logger = Logger(self.scheduler, cfg.record)
        self.total_steps = 0

        if cfg.restore_ckpt:
            self.load_ckpt(cfg.restore_ckpt)
        self.model.train()
        self.model.prior_extractor.da3_net.eval()

    def train(self) -> None:
        c = self.cfg.da3_direct
        bg = self.cfg.dataset.bg_color
        log = {"l1": 0.0, "ssim": 0.0}
        log_period = 100

        for _ in tqdm(range(self.total_steps, self.cfg.num_steps)):
            self.optimizer.zero_grad(set_to_none=True)
            data = self.fetch_data("train")
            with torch.autocast("cuda", enabled=bool(getattr(c, "mixed_precision", False))):
                data = self.model(data, is_train=True, global_step=self.total_steps)
                data = pag_pts2render(
                    data,
                    bg_color=bg,
                    min_opacity=float(c.min_opacity),
                    use_mask=bool(c.use_mask),
                )
                render_novel = data["novel_view"]["img_pred"]
                gt_novel = data["novel_view"]["img"]
                ll1 = l1_loss(render_novel, gt_novel)
                lssim = 1.0 - ssim(render_novel, gt_novel)
                loss = 0.8 * ll1 + 0.2 * lssim

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], 1.0
            )
            self.scaler.step(self.optimizer)
            self.scheduler.step()
            self.scaler.update()

            log["l1"] += 0.8 * ll1.item()
            log["ssim"] += 0.2 * lssim.item()
            self.logger.push({"l1": ll1.item(), "ssim": lssim.item()})

            if self.total_steps and self.total_steps % self.cfg.record.loss_freq == 0:
                self.logger.writer.add_scalar(
                    "lr", self.optimizer.param_groups[0]["lr"], self.total_steps
                )
            if self.total_steps and self.total_steps % log_period == 0:
                msg = "  ".join(f"{k}={v / log_period:.4f}" for k, v in log.items())
                logging.info("[step %s] %s", self.total_steps, msg)
                for key in log:
                    log[key] = 0.0
            if self.total_steps and self.total_steps % self.cfg.record.eval_freq == 0:
                self.model.eval()
                self.model.prior_extractor.da3_net.eval()
                self.run_eval()
                self.model.train()
                self.model.prior_extractor.da3_net.eval()
            if self.total_steps > 0 and self.total_steps % self.cfg.record.save_iter == 0:
                self.save_ckpt(Path(f"{self.cfg.record.ckpt_path}/iter{self.total_steps}.pth"))

            self.total_steps += 1

        self.logger.close()
        self.save_ckpt(Path(f"{self.cfg.record.ckpt_path}/{self.cfg.name}_final.pth"))

    def run_eval(self) -> None:
        bg = self.cfg.dataset.bg_color
        c = self.cfg.da3_direct
        psnr_list, ssim_list = [], []
        save_idx = np.random.randint(0, max(1, self.len_val))
        for idx in range(self.len_val):
            data = self.fetch_data("val")
            with torch.no_grad():
                data = self.model(data, is_train=False, global_step=self.total_steps)
                data = pag_pts2render(
                    data,
                    bg_color=bg,
                    min_opacity=float(c.min_opacity),
                    use_mask=bool(c.use_mask),
                )
                render_novel = data["novel_view"]["img_pred"]
                gt_novel = data["novel_view"]["img"]
                psnr_list.append(psnr(render_novel, gt_novel).mean().item())
                ssim_list.append(ssim(render_novel, gt_novel).item())
                if idx == save_idx:
                    self._save_eval_visuals(render_novel, gt_novel, data)
        val_psnr = float(np.mean(psnr_list))
        val_ssim = float(np.mean(ssim_list))
        logging.info(
            "[step %s] Val PSNR=%.4f SSIM=%.4f", self.total_steps, val_psnr, val_ssim
        )
        self.logger.write_dict(
            {"val_psnr": val_psnr, "val_ssim": val_ssim}, write_step=self.total_steps
        )

    @staticmethod
    def _img_np(t: torch.Tensor) -> np.ndarray:
        return (
            t[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
        ).astype(np.uint8)

    @staticmethod
    def _depth_np(depth: torch.Tensor, label: str) -> np.ndarray:
        import matplotlib.cm as cm

        d = depth[0, 0].detach().float().cpu().numpy()
        finite = np.isfinite(d)
        lo, hi = np.percentile(d[finite], [1, 99]) if finite.any() else (0.0, 1.0)
        img = (cm.inferno(np.clip((d - lo) / (hi - lo + 1e-6), 0, 1))[:, :, :3] * 255).astype(np.uint8)
        cv2.putText(img, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(img, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        return img

    def _save_eval_visuals(self, render_novel, gt_novel, data) -> None:
        out_dir = Path(self.cfg.record.show_path) / f"{self.total_steps:06d}"
        out_dir.mkdir(exist_ok=True, parents=True)
        render_np = self._img_np(render_novel)
        gt_np = self._img_np(gt_novel)
        cv2.imwrite(str(out_dir / "render_gt.jpg"), np.concatenate([render_np, gt_np], axis=1)[:, :, ::-1])
        depth_np = np.concatenate(
            [
                self._depth_np(data["lmain"]["depth"], "DA3 Depth L"),
                self._depth_np(data["rmain"]["depth"], "DA3 Depth R"),
            ],
            axis=1,
        )
        cv2.imwrite(str(out_dir / "depth.jpg"), depth_np[:, :, ::-1])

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

    def _saveable_state_dict(self) -> dict:
        return {
            key: value
            for key, value in self.model.state_dict().items()
            if not key.startswith("prior_extractor.da3_net.")
        }

    def load_ckpt(self, load_path: str, load_optimizer: bool = True) -> None:
        assert os.path.exists(load_path), f"Checkpoint 不存在: {load_path}"
        ckpt = torch.load(load_path, map_location="cuda", weights_only=False)
        missing, unexpected = self.model.load_state_dict(ckpt["network"], strict=False)
        missing = [key for key in missing if not key.startswith("prior_extractor.da3_net.")]
        if missing:
            logging.warning("DA3Direct missing keys: %s", missing[:8])
        if unexpected:
            logging.warning("DA3Direct unexpected keys: %s", unexpected[:8])
        if load_optimizer and "optimizer" in ckpt:
            self.total_steps = int(ckpt.get("total_steps", 0)) + 1
            self.logger.total_steps = self.total_steps
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.scheduler.load_state_dict(ckpt["scheduler"])
            if "scaler" in ckpt:
                self.scaler.load_state_dict(ckpt["scaler"])

    def save_ckpt(self, save_path: Path) -> None:
        save_path.parent.mkdir(exist_ok=True, parents=True)
        payload = {
            "total_steps": self.total_steps,
            "exp_name": self.cfg.exp_name,
            "network": self._saveable_state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        logging.info("保存 DA3Direct checkpoint -> %s", save_path)
        torch.save(payload, save_path)
        torch.save(payload, save_path.parent / "latest.pth")
