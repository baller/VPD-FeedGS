from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "saw_splat.yaml"


def ensure_project_paths() -> None:
    for path in (PROJECT_ROOT, SRC_ROOT):
        path_s = str(path)
        if path_s not in sys.path:
            sys.path.insert(0, path_s)


def load_project_module(module_name: str, path: str | Path) -> ModuleType:
    ensure_project_paths()
    path = Path(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {module_name!r} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def with_default_config(argv: list[str] | None, default_config: Path = DEFAULT_CONFIG) -> list[str]:
    args = list(sys.argv[1:] if argv is None else argv)
    has_config = any(item == "--config" or item.startswith("--config=") for item in args)
    if not has_config:
        args.extend(["--config", str(default_config)])
    return args
