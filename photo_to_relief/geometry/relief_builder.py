"""Height field + parameters -> closed relief solid.

This module is the whole geometry path. It contains no AI and no randomness: the
mesh is a pure function of the height samples and the parameters.

Stages:

1. resolve physical dimensions (aspect ratio is kept unless a height is given);
2. plan the mesh resolution and check it fits in memory;
3. tone adjustments, resampling (only if the plan asks for it), smoothing;
4. affine conversion of normalized height to millimetres;
5. grid vertices, top triangles, side walls and flat back.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from photo_to_relief.core.configuration.parameters import ReliefParameters
from photo_to_relief.core.errors import GeometryError, ParameterError
from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.geometry.grid_generator import GridAxes, build_axes
from photo_to_relief.geometry.height_conversion import HeightMapping, height_mapping
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.mesh_builder import grid_vertices, top_surface_faces
from photo_to_relief.geometry.resolution import ResolutionPlan, enforce_memory_limit, plan_resolution
from photo_to_relief.geometry.solidify import close_solid, extra_vertex_count
from photo_to_relief.heightmap.heightfield import HeightField, SourceInfo
from photo_to_relief.heightmap.resampling import resample_align_corners, smooth_gaussian
from photo_to_relief.heightmap.transformations import apply_adjustments

#: Relative aspect-ratio change above which independent scaling is reported.
ASPECT_TOLERANCE = 1e-9


@dataclass(eq=False)
class ReliefModel:
    """A generated relief solid with everything needed to inspect and reproduce it."""

    mesh: TriangleMesh
    axes: GridAxes
    plan: ResolutionPlan
    mapping: HeightMapping
    params: ReliefParameters
    source: SourceInfo
    #: Overall size of the model in millimetres as requested.
    width_mm: float
    height_mm: float
    #: True when the image aspect ratio was kept.
    aspect_preserved: bool
    notes: tuple[str, ...]
    generation_seconds: float

    @property
    def z_top(self) -> np.ndarray:
        """Top-surface heights in mm, shape ``(grid_rows, grid_cols)``.

        A view into the mesh vertices, not a copy.
        """
        count = self.axes.n_rows * self.axes.n_cols
        return self.mesh.vertices[:count, 2].reshape(self.axes.n_rows, self.axes.n_cols)


def resolve_dimensions(heightfield: HeightField, params: ReliefParameters) -> tuple[float, float, float, float, bool]:
    """Return overall width, overall height, relief width, relief height, aspect kept.

    With ``height_mm=None`` the relief area takes the pixel aspect ratio of the image
    (``cols : rows``) and the overall height follows from it.
    """
    border = params.border_width_mm
    width = params.width_mm
    relief_width = width - 2.0 * border
    if relief_width <= 0.0:
        raise ParameterError("border_width_mm leaves no room for the relief along X.")
    image_aspect = heightfield.cols / heightfield.rows
    if params.height_mm is None:
        relief_height = relief_width / image_aspect
        height = relief_height + 2.0 * border
        preserved = True
    else:
        height = params.height_mm
        relief_height = height - 2.0 * border
        if relief_height <= 0.0:
            raise ParameterError("border_width_mm leaves no room for the relief along Y.")
        preserved = abs(relief_width / relief_height - image_aspect) <= ASPECT_TOLERANCE * image_aspect
    return width, height, relief_width, relief_height, preserved


def build_relief(
    heightfield: HeightField,
    params: ReliefParameters,
    *,
    ctx: TaskContext | None = None,
) -> ReliefModel:
    """Generate the closed solid for ``heightfield`` and ``params``.

    Raises :class:`ParameterError`, :class:`ResourceLimitError`,
    :class:`GeometryError` or :class:`OperationCancelled`. Never returns a partial
    or reduced model.
    """
    ctx = ctx or null_context()
    started = time.perf_counter()
    ctx.report(0.0, "Checking parameters")
    mapping = height_mapping(params)
    width, height, relief_width, relief_height, preserved = resolve_dimensions(heightfield, params)

    plan = plan_resolution(heightfield.rows, heightfield.cols, relief_width, relief_height, params)
    enforce_memory_limit(plan, params.max_memory_bytes)

    notes: list[str] = list(heightfield.notes) + list(plan.notes)
    if not preserved:
        notes.append(
            f"Independent scaling: the relief area is {relief_width:g} x {relief_height:g} mm "
            f"(ratio {relief_width / relief_height:.6g}); the image ratio is "
            f"{heightfield.cols / heightfield.rows:.6g}."
        )

    ctx.report(0.05, "Preparing heights")
    normalized = apply_adjustments(heightfield.normalized(), params.adjustments)
    normalized = resample_align_corners(normalized, plan.relief_rows, plan.relief_cols)
    ctx.check_cancelled()
    if params.smoothing_sigma_mm > 0.0:
        normalized = smooth_gaussian(
            normalized,
            params.smoothing_sigma_mm / plan.pitch_y_mm,
            params.smoothing_sigma_mm / plan.pitch_x_mm,
        )
        notes.append(f"Surface smoothed with a {params.smoothing_sigma_mm:g} mm Gaussian.")
    ctx.report(0.2, "Converting heights to millimetres")

    axes = build_axes(width, height, plan.relief_rows, plan.relief_cols, params.border_width_mm)
    if (axes.n_rows, axes.n_cols) != (plan.grid_rows, plan.grid_cols):
        raise GeometryError("Internal error: grid size differs from the resolution plan.")

    relief_z = mapping.to_z(normalized)
    del normalized
    if mapping.border_z_mm is None:
        z = relief_z
    else:
        z = np.full((axes.n_rows, axes.n_cols), mapping.border_z_mm, dtype=np.float64)
        z[axes.relief_rows, axes.relief_cols] = relief_z
    ctx.check_cancelled()

    ctx.report(0.3, "Creating vertices")
    extra = extra_vertex_count(axes.n_rows, axes.n_cols)
    vertices = grid_vertices(axes.xs, axes.ys, z, extra=extra)
    del z, relief_z
    z_view = vertices[: axes.n_rows * axes.n_cols, 2].reshape(axes.n_rows, axes.n_cols)

    faces = top_surface_faces(
        z_view,
        diagonal=params.diagonal,
        total_vertices=vertices.shape[0],
        ctx=ctx.subrange(0.35, 0.9),
    )
    ctx.report(0.9, "Closing the solid")
    mesh = close_solid(vertices, faces, axes.n_rows, axes.n_cols)
    del faces
    ctx.report(1.0, "Relief generated")

    return ReliefModel(
        mesh=mesh,
        axes=axes,
        plan=plan,
        mapping=mapping,
        params=params,
        source=heightfield.source,
        width_mm=width,
        height_mm=height,
        aspect_preserved=preserved,
        notes=tuple(notes),
        generation_seconds=time.perf_counter() - started,
    )
