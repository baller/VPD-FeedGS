from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import yaml


_FLOAT_PATTERN = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$"
)


class ConfigNode(dict):
    """Small attribute-access config object for YAML training configs."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = _to_config(value)

    def clone(self) -> "ConfigNode":
        return _to_config(deepcopy(dict(self)))

    def to_dict(self) -> dict[str, Any]:
        return _to_plain(self)


def _to_config(value: Any) -> Any:
    if isinstance(value, dict):
        return ConfigNode({k: _to_config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_config(v) for v in value]
    if isinstance(value, str) and _FLOAT_PATTERN.match(value):
        return float(value)
    return value


def _to_plain(value: Any) -> Any:
    if isinstance(value, ConfigNode):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain(v) for v in value]
    return value


def load_config(path: str | Path) -> ConfigNode:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return _to_config(raw)


def resolve_method_flags(cfg) -> dict[str, bool]:
    """Return normalized method feature flags from a loaded config."""
    return {
        "use_sapd": bool(cfg.method.use_sapd),
        "use_bgl": bool(cfg.method.use_bgl),
        "use_wgs": bool(cfg.method.use_wgs),
    }
