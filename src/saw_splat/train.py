from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from saw_splat.entrypoints import DEFAULT_CONFIG, ensure_project_paths

ensure_project_paths()

from saw_splat.config import load_config
from saw_splat.train_recorder import file_backup

from saw_splat.trainer import SAWSplatTrainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAW-Splat training")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--restore_ckpt", default=None)
    parser.add_argument("--exp_name", default=None)
    parser.add_argument("--da3_checkpoint", default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--use_sapd", action="store_true", help="Enable SAPD pseudo-depth path.")
    parser.add_argument("--use_bgl", action="store_true", help="Enable bounded Gaussian lifting residual.")
    parser.add_argument("--use_wgs", action="store_true", help="Enable WGS parent+child Gaussian path.")
    parser.add_argument("--wgs_version", default=None, choices=["deterministic", "learned"])
    return parser.parse_args(argv)


def _apply_overrides(cfg, args: argparse.Namespace):
    cfg.name = "saw_splat"
    cfg.method.name = "saw_splat"
    if args.da3_checkpoint:
        cfg.pagsplat.da3_checkpoint = args.da3_checkpoint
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
    cfg.wgs.depth_weight = 0.0
    return cfg


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s",
    )
    args = parse_args(argv)
    cfg = _apply_overrides(load_config(args.config), args)

    today = datetime.today()
    exp_name = args.exp_name or f"saw_splat_{today.month:02d}{today.day:02d}"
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

    trainer = SAWSplatTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
