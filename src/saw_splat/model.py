from __future__ import annotations

from saw_splat.model_core import PAGSplat, build_pag_splat


def build_saw_splat(**kwargs) -> PAGSplat:
    """Build the SAW-Splat model."""
    return build_pag_splat(**kwargs)


__all__ = ["PAGSplat", "build_saw_splat", "build_pag_splat"]
