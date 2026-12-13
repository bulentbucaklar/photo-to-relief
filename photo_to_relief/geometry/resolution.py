"""Mesh resolution planning.

Decides how many vertices the relief gets and states plainly whether the height map
is resampled. Final-quality output is never reduced automatically: when the estimate
exceeds the memory limit, generation is refused with an explanation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from photo_to_relief.core.configuration.parameters import MeshQuality, ReliefParameters
from photo_to_relief.core.errors import ParameterError, ResourceLimitError
from photo_to_relief.core.memory import available_memory_bytes

BYTES_PER_VERTEX = 24  # 3 x float64
BYTES_PER_FACE = 12  # 3 x int32
#: Transient bytes per triangle of the most demanding stage, on top of the mesh itself.
#: Measured on an 8.4 million triangle solid: mesh validation 123, full export
#: verification (reopen, weld, validate again) 183. Rounded up.
VALIDATION_BYTES_PER_FACE = 200
STL_HEADER_BYTES = 84
STL_BYTES_PER_FACE = 50
#: Fraction of currently available physical memory a job may plan to use.
AUTOMATIC_MEMORY_FRACTION = 0.8


def solid_counts(grid_rows: int, grid_cols: int) -> tuple[int, int]:
    """Vertex and triangle count of the closed solid for a ``rows x cols`` top grid."""
    perimeter = 2 * (grid_rows + grid_cols) - 4
    vertices = grid_rows * grid_cols + perimeter + 1
    triangles = 2 * (grid_rows - 1) * (grid_cols - 1) + 3 * perimeter
    return vertices, triangles


@dataclass(frozen=True)
class ResolutionPlan:
    source_rows: int
    source_cols: int
    #: Samples across the relief area after any resampling.
    relief_rows: int
    relief_cols: int
    #: Top-surface grid including border rings.
    grid_rows: int
    grid_cols: int
    relief_width_mm: float
    relief_height_mm: float
    pitch_x_mm: float
    pitch_y_mm: float
    source_pitch_x_mm: float
    source_pitch_y_mm: float
    resampled: bool
    upsampled: bool
    vertex_count: int
    triangle_count: int
    mesh_bytes: int
    working_bytes: int
    stl_bytes: int
    notes: tuple[str, ...] = ()


def plan_resolution(
    source_rows: int,
    source_cols: int,
    relief_width_mm: float,
    relief_height_mm: float,
    params: ReliefParameters,
) -> ResolutionPlan:
    """Choose the relief sample grid for ``params.mesh_quality``."""
    if source_rows < 2 or source_cols < 2:
        raise ParameterError("The height map needs at least 2 x 2 samples.")
    if relief_width_mm <= 0.0 or relief_height_mm <= 0.0:
        raise ParameterError("The relief area must have positive width and height.")

    notes: list[str] = []
    quality = params.mesh_quality
    if quality is MeshQuality.SOURCE:
        rows, cols = source_rows, source_cols
    elif quality is MeshQuality.TARGET_PITCH:
        pitch = params.target_pitch_mm
        if pitch is None or pitch <= 0.0:
            raise ParameterError("target_pitch_mm must be positive for target-pitch quality.")
        cols = max(2, round(relief_width_mm / pitch) + 1)
        rows = max(2, round(relief_height_mm / pitch) + 1)
    else:
        budget = params.preview_max_triangles
        source_triangles = 2 * (source_rows - 1) * (source_cols - 1)
        if source_triangles <= budget:
            rows, cols = source_rows, source_cols
        else:
            scale = math.sqrt(budget / source_triangles)
            cols = max(2, int((source_cols - 1) * scale) + 1)
            rows = max(2, int((source_rows - 1) * scale) + 1)
            notes.append(
                "Preview resolution: the mesh is coarser than the height map. "
                "Do not export a preview as final geometry."
            )

    resampled = (rows, cols) != (source_rows, source_cols)
    upsampled = rows > source_rows or cols > source_cols
    if upsampled:
        notes.append(
            "The mesh is finer than the height map: added vertices are interpolated and "
            "carry no additional detail."
        )
    elif resampled and quality is MeshQuality.TARGET_PITCH:
        notes.append(
            "The mesh is coarser than the height map: detail below the vertex spacing is "
            "averaged out."
        )

    rings = 4 if params.border_width_mm > 0.0 else 0
    grid_rows, grid_cols = rows + rings, cols + rings
    vertex_count, triangle_count = solid_counts(grid_rows, grid_cols)
    mesh_bytes = vertex_count * BYTES_PER_VERTEX + triangle_count * BYTES_PER_FACE
    samples = grid_rows * grid_cols
    working_bytes = mesh_bytes + samples * 12 + triangle_count * VALIDATION_BYTES_PER_FACE

    return ResolutionPlan(
        source_rows=source_rows,
        source_cols=source_cols,
        relief_rows=rows,
        relief_cols=cols,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        relief_width_mm=relief_width_mm,
        relief_height_mm=relief_height_mm,
        pitch_x_mm=relief_width_mm / (cols - 1),
        pitch_y_mm=relief_height_mm / (rows - 1),
        source_pitch_x_mm=relief_width_mm / (source_cols - 1),
        source_pitch_y_mm=relief_height_mm / (source_rows - 1),
        resampled=resampled,
        upsampled=upsampled,
        vertex_count=vertex_count,
        triangle_count=triangle_count,
        mesh_bytes=mesh_bytes,
        working_bytes=working_bytes,
        stl_bytes=STL_HEADER_BYTES + triangle_count * STL_BYTES_PER_FACE,
        notes=tuple(notes),
    )


def enforce_memory_limit(plan: ResolutionPlan, max_memory_bytes: int | None) -> None:
    """Raise :class:`ResourceLimitError` when the plan does not fit in memory.

    With ``max_memory_bytes=None`` the limit is a fraction of the physical memory
    that is free right now; if that cannot be determined no limit is applied.
    """
    if max_memory_bytes is not None:
        limit: int | None = max_memory_bytes
        origin = "configured limit"
    else:
        available = available_memory_bytes()
        limit = None if available is None else int(available * AUTOMATIC_MEMORY_FRACTION)
        origin = "80 % of free physical memory"
    if limit is not None and plan.working_bytes > limit:
        raise ResourceLimitError(
            f"This mesh needs about {plan.working_bytes / 2**30:.2f} GiB of working memory "
            f"({plan.triangle_count:,} triangles, {plan.vertex_count:,} vertices); the "
            f"{origin} is {limit / 2**30:.2f} GiB. Nothing was reduced automatically. "
            "Choose a coarser target pitch, or raise the memory limit."
        )
