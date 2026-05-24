from __future__ import annotations

from .entrypoints import PROJECT_ROOT, load_project_module


_train_module = load_project_module("_saw_splat_project_train", PROJECT_ROOT / "src" / "train.py")


class SAWSplatTrainer(_train_module.SAWSplatProjectTrainer):
    """SAW-Splat trainer entry class kept separate from other method trainers."""


move_data_to_cuda = _train_module.move_data_to_cuda

__all__ = ["SAWSplatTrainer", "move_data_to_cuda"]
