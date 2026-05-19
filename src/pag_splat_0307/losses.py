"""0307(good) PAG-Splat loss entrypoints.

The implementations live in ``trainer.py`` to preserve the experiment snapshot
layout; this module gives follow-up work a stable import location.
"""

from .trainer import (
    chamfer_distance_loss,
    edge_aware_smooth_loss,
    orientation_consistency_loss,
    scale_isotropy_loss,
    warp_consistency_loss,
)

__all__ = [
    "chamfer_distance_loss",
    "edge_aware_smooth_loss",
    "orientation_consistency_loss",
    "scale_isotropy_loss",
    "warp_consistency_loss",
]

