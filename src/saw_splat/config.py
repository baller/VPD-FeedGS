from __future__ import annotations


def resolve_method_flags(cfg) -> dict[str, bool]:
    """Return normalized method feature flags from a loaded config."""
    return {
        "use_sapd": bool(cfg.method.use_sapd),
        "use_bgl": bool(cfg.method.use_bgl),
        "use_wgs": bool(cfg.method.use_wgs),
    }
