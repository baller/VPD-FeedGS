from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_saw_splat_config_disables_depth_wavelet_weight():
    from saw_splat.config import load_config

    cfg = load_config(SRC / "saw_splat" / "saw_splat.yaml")

    assert cfg.name == "saw_splat"
    assert cfg.method.name == "saw_splat"
    assert cfg.method.use_sapd is True
    assert cfg.method.use_bgl is True
    assert cfg.method.use_wgs is True
    assert cfg.wgs.version != "soft"
    assert cfg.wgs.version == "deterministic"
    assert cfg.wgs.depth_weight == 0.0


def test_saw_splat_wrappers_inject_method_default_config():
    from saw_splat.entrypoints import DEFAULT_CONFIG, with_default_config

    args = with_default_config(["--ckpt", "x.pth"])

    assert args[-2:] == ["--config", str(DEFAULT_CONFIG)]
    assert with_default_config(["--config", "custom.yaml"]) == ["--config", "custom.yaml"]


def test_saw_splat_entrypoints_import_without_model_construction():
    from saw_splat.train import parse_args
    import saw_splat.test as saw_test
    import saw_splat.run_interpolation as saw_interp

    args = parse_args(["--num_steps", "1"])

    assert args.config.endswith("saw_splat.yaml")
    assert callable(saw_test.main)
    assert callable(saw_interp.main)
