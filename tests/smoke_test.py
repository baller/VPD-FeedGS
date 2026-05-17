from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_config_and_core_imports():
    from vpd_feedgs.config import load_config
    from vpd_feedgs.model import PAGSplat, build_pag_splat
    from vpd_feedgs.rendering import pts2render
    from data.datasets import build_pag_dataset

    cfg = load_config(ROOT / "config" / "vpd_feedgs.yaml")
    assert cfg.name == "vpd_feedgs"
    assert cfg.pagsplat.feat_channels == 256
    assert cfg.dataset.target_hw == [512, 512]
    assert PAGSplat is not None
    assert build_pag_splat is not None
    assert pts2render is not None
    assert build_pag_dataset is not None


if __name__ == "__main__":
    test_config_and_core_imports()
    print("smoke ok")
