from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_pag_splat_0307_package_exports_core_entrypoints():
    from pag_splat_0307.model import PAGSplat, build_pag_splat
    from pag_splat_0307.trainer import PAGSplat0307Trainer

    assert PAGSplat.__name__ == "PAGSplat"
    assert callable(build_pag_splat)
    assert PAGSplat0307Trainer.__name__ == "PAGSplat0307Trainer"


def test_pag_splat_0307_config_selects_legacy_method():
    cfg_path = ROOT / "config" / "pag_splat_0307.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())

    assert cfg["method"]["name"] == "pag_splat_0307"
    assert cfg["method"]["use_sapd"] is False
    assert cfg["method"]["use_bgl"] is False
    assert cfg["method"]["use_wgs"] is False
    assert cfg["dataset"]["source_id"] == [0, 1]
    assert cfg["dataset"]["train_novel_id"] == [2, 3, 4, 5]


def test_pag_splat_0307_resolves_cached_da3_checkpoint_when_available():
    from pag_splat_0307.model import resolve_da3_checkpoint

    resolved = resolve_da3_checkpoint("depth-anything/DA3-LARGE")

    assert resolved is not None
    assert "models--depth-anything--DA3-LARGE" in resolved or resolved == "depth-anything/DA3-LARGE"
