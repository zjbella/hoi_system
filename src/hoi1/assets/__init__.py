"""HOI asset registrations (robot + scene objects)."""

from . import g1_inspire  # noqa: F401
from . import objects  # noqa: F401

from .g1_inspire import (
    BODY_NAMES_SIMULATION,
    JOINT_NAMES_SIMULATION,
    JOINT_SYMMETRY_MAPPING,
    SPATIAL_SYMMETRY_MAPPING,
    make_cfg,
    make_isaaclab_cfg,
    make_mjlab_cfg,
)
from .objects import hoi_object

__all__ = [
    "BODY_NAMES_SIMULATION",
    "JOINT_NAMES_SIMULATION",
    "JOINT_SYMMETRY_MAPPING",
    "SPATIAL_SYMMETRY_MAPPING",
    "hoi_object",
    "make_cfg",
    "make_isaaclab_cfg",
    "make_mjlab_cfg",
]
