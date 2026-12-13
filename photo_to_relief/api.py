"""The small public API behind ``import photo_to_relief``.

    rgb, _ = photo_to_relief.load_picture("panel.jpg")
    region = photo_to_relief.PhotoRegion(corners=((0, 0), (w, 0), (w, h), (0, h)))
    params = photo_to_relief.PhotoReliefParameters(width_mm=600, height_mm=800)
    result = photo_to_relief.photo_relief(rgb, region, params, photo_to_relief.load_depth_estimator())
    photo_to_relief.relief_to_stl(result.heightfield, width_mm=600, height_mm=800,
                                  relief_height_mm=result.relief_height_mm, out_path="panel.stl")
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from photo_to_relief.ai.depth_estimation import DepthEstimator, load_estimator
from photo_to_relief.ai.model_registry import DEFAULT_DEPTH_MODEL, get_model
from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile
from photo_to_relief.core.configuration.parameters import GeometryMode, ReliefParameters
from photo_to_relief.core.errors import ExportError
from photo_to_relief.exporters.verification import VerificationLevel
from photo_to_relief.heightmap.heightfield import HeightField, heightfield_from_array
from photo_to_relief.photo.rectify import load_colour
from photo_to_relief.pipeline.relief_pipeline import ExportReport, export_stl, generate_relief


def load_picture(path: str | os.PathLike[str]) -> tuple[np.ndarray, str]:
    """Read a picture as 8-bit RGB. Returns the picture and the SHA-256 of the file."""
    return load_colour(path)


def load_depth_estimator(model_key: str = DEFAULT_DEPTH_MODEL, device: str | None = None) -> DepthEstimator:
    """Load an installed depth model (``photo-to-relief models --download`` installs it). Never downloads."""
    return load_estimator(get_model(model_key), device)


def relief_to_stl(
    heightfield: HeightField | np.ndarray,
    width_mm: float,
    relief_height_mm: float,
    out_path: str | os.PathLike[str],
    *,
    height_mm: float | None = None,
    thickness_mm: float = 36.0,
    tool_diameter_mm: float = 6.0,
) -> ExportReport:
    """Cut a relief into the top of a block and write a verified binary STL.

    ``heightfield``: normalized heights, 1 = stock face, 0 = ``relief_height_mm`` below it
    (a :class:`HeightField` or a 2-D array in 0..1). The block is ``width_mm`` x ``height_mm``
    (default: the array's proportions) x ``thickness_mm``. Raises
    :class:`~photo_to_relief.core.errors.PhotoToReliefError` when the solid cannot be built or the
    written file fails verification; nothing is left at ``out_path`` when the mesh is invalid.
    """
    field = heightfield if isinstance(heightfield, HeightField) else heightfield_from_array(
        np.asarray(heightfield, dtype=np.float64), description="array")
    params = ReliefParameters(width_mm=width_mm, height_mm=height_mm, mode=GeometryMode.SOLID,
                              relief_height_mm=relief_height_mm, total_thickness_mm=thickness_mm)
    material = MaterialProfile(stock_thickness_mm=thickness_mm, tool_diameter_mm=tool_diameter_mm,
                               max_machining_depth_mm=min(MDF_36.max_machining_depth_mm, thickness_mm))
    relief = generate_relief(field, params, material)
    if not relief.inspection.export_allowed:
        raise ExportError("The relief solid failed mesh validation; no STL was written.\n"
                          + relief.inspection.to_text())
    report = export_stl(relief, Path(out_path), level=VerificationLevel.FULL)
    if not report.verified:
        raise ExportError("The written STL failed verification:\n" + "\n".join(report.summary_lines()))
    return report
