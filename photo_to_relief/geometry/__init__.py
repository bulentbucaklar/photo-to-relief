"""Deterministic geometry engine: height grid -> closed triangle solid."""

from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.relief_builder import ReliefModel, build_relief

__all__ = ["ReliefModel", "TriangleMesh", "build_relief"]
