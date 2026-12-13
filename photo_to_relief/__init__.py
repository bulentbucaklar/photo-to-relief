"""photo-to-relief: turn a photograph of a relief into a clean, watertight STL for 3-axis CNC.

All geometry produced by this package is expressed in millimetres. The public names below are
loaded on first use, so ``import photo_to_relief`` stays light and never loads an AI framework.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

#: Unit of every length, coordinate and dimension in this package.
LENGTH_UNIT = "mm"

_LAZY = {
    "photo_relief": "photo_to_relief.photo.pipeline",
    "PhotoReliefResult": "photo_to_relief.photo.pipeline",
    "PhotoRegion": "photo_to_relief.photo.parameters",
    "PhotoReliefParameters": "photo_to_relief.photo.parameters",
    "PanelShape": "photo_to_relief.photo.parameters",
    "ShapeSource": "photo_to_relief.photo.parameters",
    "load_picture": "photo_to_relief.api",
    "load_depth_estimator": "photo_to_relief.api",
    "relief_to_stl": "photo_to_relief.api",
    "PhotoToReliefError": "photo_to_relief.core.errors",
}

__all__ = ["__version__", "LENGTH_UNIT", *_LAZY]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'photo_to_relief' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
