
import os
import json
import shutil
import logging
import subprocess
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


def _run_git_command(repo: Path, args: list[str]) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.stdout.strip(), None
    except Exception as exc:
        return None, str(exc)


def _git_info(repo: Path) -> dict:
    repo = repo.resolve()
    root, root_error = _run_git_command(repo, ["rev-parse", "--show-toplevel"])
    head, head_error = _run_git_command(repo, ["rev-parse", "HEAD"])
    branch, branch_error = _run_git_command(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
    status, status_error = _run_git_command(repo, ["status", "--short"])
    return {
        "path": str(repo),
        "root": root,
        "root_error": root_error,
        "head": head,
        "head_error": head_error,
        "branch": branch,
        "branch_error": branch_error,
        "dirty": bool(status),
        "status_short": status,
        "status_error": status_error,
    }


def _to_plain_cfg(cfg):
    if hasattr(cfg, "to_dict"):
        return cfg.to_dict()
    if isinstance(cfg, dict):
        return {key: _to_plain_cfg(value) for key, value in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [_to_plain_cfg(value) for value in cfg]
    return cfg


def _copy_path(src: Path, dst: Path) -> None:
    if not src.exists():
        logging.warning("backup source does not exist: %s", src)
        return
    if src.is_dir():
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
        )
    else:
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(src, dst)


def file_backup(exp_path, cfg, train_script):
    """Snapshot the lightweight VPD-FeedGS training code for reproducibility."""
    exp_dir = Path(exp_path)
    exp_dir.mkdir(exist_ok=True, parents=True)

    train_script = Path(train_script).resolve()
    project_root = train_script.parents[1]

    backup_items = [
        "src/train.py",
        "src/vpd_feedgs",
        "src/pag_splat_0307",
        "src/ffs_cags",
        "src/da3_direct",
        "src/saw_splat",
        "src/third_party/gaussian_renderer",
        "data",
        "config",
        "tests",
        "README.md",
        "enviroment.yml",
    ]
    for relative in backup_items:
        _copy_path(project_root / relative, exp_dir / relative)

    cfg_path = exp_dir / "cfg.json"
    with cfg_path.open("w", encoding="utf-8") as json_file:
        json.dump(_to_plain_cfg(cfg), json_file, indent=2, ensure_ascii=False)

    source_root = Path(os.environ.get("GPS_PLUS_SOURCE_ROOT", "/data/sifang/GPS_plus"))
    git_metadata = {
        "project": _git_info(project_root),
        "upstream_gps_plus": _git_info(source_root) if source_root.exists() else None,
        "backup_items": backup_items,
        "excluded": [
            "experiments",
            ".git",
            "__pycache__",
            "src/third_party/gaussian_splatting",
        ],
    }
    with (exp_dir / "git_metadata.json").open("w", encoding="utf-8") as json_file:
        json.dump(git_metadata, json_file, indent=2, ensure_ascii=False)


class Logger:
    def __init__(self, scheduler, cfg):
        self.scheduler = scheduler
        self.sum_freq = cfg.loss_freq
        self.log_dir = cfg.logs_path
        self.total_steps = 0
        self.running_loss = {}
        self.writer = SummaryWriter(log_dir=self.log_dir)

    def _print_training_status(self):
        metrics_data = [self.running_loss[k] / self.sum_freq for k in sorted(self.running_loss.keys())]
        training_str = "[{:6d}, {:10.7f}] ".format(self.total_steps, self.scheduler.get_last_lr()[0])
        metrics_str = ("{:10.4f}, " * len(metrics_data)).format(*metrics_data)

        # print the training status
        logging.info(f"Training Metrics ({self.total_steps}): {training_str + metrics_str}")

        if self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir)

        for k in self.running_loss:
            self.writer.add_scalar(k, self.running_loss[k] / self.sum_freq, self.total_steps)
            self.running_loss[k] = 0.0

    def push(self, metrics):
        for key in metrics:
            if key not in self.running_loss:
                self.running_loss[key] = 0.0

            self.running_loss[key] += metrics[key]

        if self.total_steps and self.total_steps % self.sum_freq == 0:
            self._print_training_status()
            self.running_loss = {}

        self.total_steps += 1

    def write_dict(self, results, write_step):
        if self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir)

        for key in results:
            self.writer.add_scalar(key, results[key], write_step)

    def close(self):
        self.writer.close()
