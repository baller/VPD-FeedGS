from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def _intr() -> np.ndarray:
    return np.array([[4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _extr(tx: float) -> np.ndarray:
    extr = np.eye(4, dtype=np.float32)[:3]
    extr[0, 3] = tx
    return extr


def _make_legacy_sample(root: Path) -> None:
    sample = "scene_a"
    for cam_id in range(4):
        _write_image(root / "img" / sample / f"{cam_id}.jpg", (cam_id * 40, 10, 20))

    param_dir = root / "parameter" / sample
    param_dir.mkdir(parents=True, exist_ok=True)
    with (param_dir / "0_1.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "intr0": _intr().tolist(),
                "intr1": _intr().tolist(),
                "extr0": _extr(0.0).tolist(),
                "extr1": _extr(0.1).tolist(),
            },
            f,
        )
    for cam_id in [2, 3]:
        np.save(param_dir / f"{cam_id}_intrinsic.npy", _intr())
        np.save(param_dir / f"{cam_id}_extrinsic.npy", _extr(float(cam_id) * 0.1))


def _cfg() -> SimpleNamespace:
    return SimpleNamespace(
        source_id=[0, 1],
        train_novel_id=[3],
        val_novel_id=[2],
        legacy_novel_ids=[2, 3],
        target_hw=None,
        bg_color=[0, 0, 0],
        znear=0.01,
        zfar=100.0,
        trans=[0.0, 0.0, 0.0],
        scale=1.0,
        train_boost=1,
        val_boost=1,
        min_cam_gap=1,
        max_cam_gap=2,
    )


def test_legacy_dataset_uses_fixed_source_and_configured_train_novel(tmp_path):
    from data.datasets import PAGLegacyDataset

    _make_legacy_sample(tmp_path)
    dataset = PAGLegacyDataset(str(tmp_path), _cfg(), phase="train")

    for _ in range(12):
        item = dataset[0]
        assert item["cam_id_l"] == 0
        assert item["cam_id_r"] == 1
        assert item["cam_id_n"] == 3


def test_legacy_dataset_uses_fixed_source_and_configured_val_novel(tmp_path):
    from data.datasets import PAGLegacyDataset

    _make_legacy_sample(tmp_path)
    dataset = PAGLegacyDataset(str(tmp_path), _cfg(), phase="val")

    item = dataset[0]
    assert item["cam_id_l"] == 0
    assert item["cam_id_r"] == 1
    assert item["cam_id_n"] == 2
