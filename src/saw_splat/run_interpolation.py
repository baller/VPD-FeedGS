from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from saw_splat.entrypoints import PROJECT_ROOT, load_project_module, with_default_config


_interp_module = load_project_module(
    "_saw_splat_project_run_interpolation",
    PROJECT_ROOT / "run_interpolation.py",
)


def main(argv: list[str] | None = None) -> None:
    _interp_module.main(with_default_config(argv))


if __name__ == "__main__":
    main()
