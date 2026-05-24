from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_config_and_core_imports():
    from saw_splat.config import load_config
    from saw_splat.model import PAGSplat, build_pag_splat
    from saw_splat.rendering import pts2render
    from saw_splat.config import resolve_method_flags
    from data.datasets import build_pag_dataset

    cfg = load_config(ROOT / "config" / "saw_splat.yaml")
    assert cfg.name == "saw_splat"
    assert cfg.pagsplat.feat_channels == 256
    assert cfg.dataset.target_hw == [1024, 1024]
    assert cfg.method.name == "saw_splat"
    assert cfg.method.use_sapd is True
    assert cfg.method.use_bgl is True
    assert cfg.method.use_wgs is True
    assert set(cfg.method.keys()) == {"name", "use_sapd", "use_bgl", "use_wgs"}
    assert cfg.sapd.affine_space == "inverse_depth"
    assert cfg.bgl.delta_schedule.enable_step == 5000
    assert cfg.bgl.delta_schedule.end_delta == 0.10
    assert cfg.wgs.version == "deterministic"
    assert cfg.wgs.split_ratio == 0.15
    assert cfg.loss.chamfer == 0.50
    flags = resolve_method_flags(cfg)
    assert flags == {
        "use_sapd": True,
        "use_bgl": True,
        "use_wgs": True,
    }
    assert PAGSplat is not None
    assert build_pag_splat is not None
    assert pts2render is not None
    assert build_pag_dataset is not None


if __name__ == "__main__":
    test_config_and_core_imports()
    print("smoke ok")
