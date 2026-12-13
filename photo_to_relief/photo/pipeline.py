"""Photograph of a relief -> clean, machinable height map.

The steps, in order:

1. the panel is cut out of the photograph and seen head-on (:mod:`.rectify`);
2. a depth network estimates which parts are nearer (overall shape only);
3. the plane the relief stands on is removed and the shape is normalized;
4. fine detail is read from the picture's shading and added, calibrated against the
   depth estimate (:mod:`.shading`);
5. the result is resampled to the output grid in millimetres and smoothed;
6. the outline gets a frameless clean edge, and every point is made reachable by the
   finishing tool (:mod:`.finishing`).

The network never produces geometry: its output is one input of step 3. Everything
after it is deterministic, and the result is a normalized height map that goes through
the same solid builder, validation and export as any other height map.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from photo_to_relief.ai.depth_estimation import DepthEstimator, estimate_fused
from photo_to_relief.cnc.tool_reach import ToolReachReport
from photo_to_relief.core.errors import ParameterError
from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.heightmap.heightfield import HeightField, heightfield_from_array
from photo_to_relief.imaging.preview import fit_picture, shaded_picture
from photo_to_relief.photo.finishing import ease_to_edge, panel_geometry, tool_clean
from photo_to_relief.photo.parameters import (
    PanelShape,
    PhotoRegion,
    PhotoReliefParameters,
    ShapeSource,
)
from photo_to_relief.photo.rectify import fill_masks, rectify_panel
from photo_to_relief.photo.shading import (
    clean_surface,
    equalize_contrast,
    light_text,
    remove_trend,
    shading_detail,
    shading_relief,
)

#: The shading detail is never read below this size (pixels of the rectified picture).
MIN_CROSSOVER_PX = 4.0
#: Share of the lowest samples treated as the floor when the shape is normalized.
FLOOR_PERCENTILE = 0.5


@dataclass(eq=False)
class PhotoReliefResult:
    #: Normalized heights (1 = stock face, 0 = deepest cut), row 0 at the top edge.
    heightfield: HeightField
    #: Actual deepest cut below the stock face.
    relief_height_mm: float
    width_mm: float
    height_mm: float
    output_pitch_mm: float
    shape: PanelShape
    tool_reach: ToolReachReport
    #: Size of one pixel of the rectified photograph on the finished panel.
    source_pixel_mm: float
    #: Cut depth of the flat land the outline ends on.
    edge_level_mm: float
    light_direction: str
    detail_gain: float
    detail_correlation: float
    model_name: str
    seconds: float
    notes: list[str] = field(default_factory=list)
    #: BGR ``uint8`` pictures for visual checking: source, depth, height, shaded, comparison.
    diagnostics: dict[str, np.ndarray] = field(default_factory=dict)

    def summary_lines(self) -> list[str]:
        rows, cols = self.heightfield.data.shape
        reach = self.tool_reach
        lines = [
            "Photo relief",
            f"  panel: {self.width_mm:g} x {self.height_mm:g} mm, {self.shape.value}; "
            f"{cols} x {rows} samples at {self.output_pitch_mm:.3f} mm",
            f"  source: one photo pixel = {self.source_pixel_mm:.2f} mm on the panel",
            f"  depth model: {self.model_name}" + ("" if self.model_name == "not used" else " (overall shape only)"),
            f"  shading: light {self.light_direction}" + ("" if self.model_name == "not used" else
                                                         f"; agreement with the depth estimate {self.detail_correlation:.2f}"),
            f"  deepest cut: {self.relief_height_mm:.2f} mm below the stock face; outline ends flat at "
            f"{self.edge_level_mm:.2f} mm",
            f"  tool {reach.tool_diameter_mm:g} mm {reach.tool_type.value}: "
            + ("reaches the whole surface" if reach.reachable else "CANNOT reach the whole surface")
            + f" (largest remainder {reach.max_uncut_mm:.3f} mm, tolerance {reach.tolerance_mm:g} mm)",
            f"  time: {self.seconds:.1f} s",
        ]
        return lines + [f"  note: {note}" for note in self.notes]


def _normalize(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
    low = float(np.percentile(values[inside], FLOOR_PERCENTILE))
    high = float(values[inside].max())
    if not high > low:
        return np.zeros(values.shape, dtype=np.float64)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _fill_outside(values: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """Outside a round panel the picture shows the wall: continue the panel's own rim values there."""
    if inside.all():
        return values
    _, labels = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    rows, cols = np.nonzero(inside)
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.float64)
    lookup[labels[rows, cols]] = values[rows, cols]
    return np.where(inside, values, lookup[labels])


def _comparison(source: np.ndarray, shaded: np.ndarray) -> np.ndarray:
    rows = shaded.shape[0]
    left = cv2.resize(source, (max(int(round(source.shape[1] * rows / source.shape[0])), 1), rows),
                      interpolation=cv2.INTER_AREA if source.shape[0] > rows else cv2.INTER_CUBIC)
    gap = np.full((rows, max(rows // 60, 4), 3), 255, dtype=np.uint8)
    return np.hstack((left, gap, shaded))


def photo_relief(
    rgb: np.ndarray,
    region: PhotoRegion,
    params: PhotoReliefParameters,
    estimator: DepthEstimator | None,
    *,
    description: str = "photograph",
    sha256: str | None = None,
    ctx: TaskContext | None = None,
) -> PhotoReliefResult:
    """Turn the panel shown in ``rgb`` (8-bit RGB) into a height map for machining.

    ``estimator`` may be ``None`` when the shape is read from shading alone.
    """
    ctx = ctx or null_context()
    started = time.perf_counter()
    params.validate()
    region.validate(rgb.shape)
    if estimator is None and params.shape_source is not ShapeSource.SHADING:
        raise ParameterError("Reading the overall shape needs a depth model; none was given.")
    notes: list[str] = []

    # ---------------------------------------------------------------- 1 the panel, head-on
    ctx.report(0.02, "Cutting the panel out of the photograph")
    picture = rectify_panel(fill_masks(rgb, region.masks), region, params.width_mm / params.height_mm)
    picture_rows, picture_cols = picture.shape[:2]
    source_pixel = max(params.width_mm / picture_cols, params.height_mm / picture_rows)
    in_picture = panel_geometry(params.shape, params.width_mm, params.height_mm, picture_rows, picture_cols).inside
    if source_pixel > params.tool_diameter_mm / 2.0:  # coarser than the tool radius
        notes.append(
            f"The photograph is coarse for this panel size (one pixel = {source_pixel:.1f} mm): "
            "the result cannot show detail finer than that.")

    short_side = min(picture_rows, picture_cols)
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gain = correlation = 0.0
    if params.shape_source is ShapeSource.SHADING:
        # ------------------------------------------------------------ 2-4 from light and shade alone
        ctx.report(0.20, "Reading the relief from light and shade")
        model_name = "not used"
        light_text_ = light_text(params.light) + " (given, not measured)"
        surface = _normalize(shading_relief(gray, in_picture, params.shading_scale * short_side, params.light), in_picture)
        shape = surface
    else:
        # ------------------------------------------------------------ 2-3 overall shape
        assert estimator is not None  # checked above
        ctx.report(0.08, f"Estimating depth ({estimator.name})")
        ctx.check_cancelled()
        model_name = estimator.name
        estimate = _fill_outside(estimate_fused(estimator, picture).astype(np.float64), in_picture)
        shape = _normalize(remove_trend(estimate, in_picture, order=params.ground_order), in_picture)

        # ------------------------------------------------------------ 4 detail from shading
        ctx.report(0.30, "Reading fine detail from the shading")
        ctx.check_cancelled()
        surface = shape
        light_text_ = "not used"
        if params.detail_strength > 0.0:
            crossover = max(MIN_CROSSOVER_PX, params.detail_scale * short_side)
            detail = shading_detail(gray, shape, in_picture, crossover)
            gain, correlation, light_text_ = detail.gain, detail.correlation, detail.light_direction_text
            if detail.gain > 0.0:
                surface = _normalize(shape + params.detail_strength * detail.detail, in_picture)
            else:
                notes.append(
                    f"The shading does not agree with the depth estimate (agreement {correlation:.2f}); "
                    "no detail was taken from it.")
    if params.local_contrast > 0.0:
        equal = equalize_contrast(surface, in_picture, params.contrast_window * short_side, params.contrast_floor)
        surface = (1.0 - params.local_contrast) * surface + params.local_contrast * equal
    ctx.report(0.36, "Cleaning the surface")
    surface = clean_surface(_normalize(surface, in_picture), short_side, params.clean_strength)
    surface = _normalize(surface, in_picture) ** params.gamma

    # ---------------------------------------------------------------- 5 output grid
    ctx.report(0.40, "Resampling to the output grid")
    pitch = params.pitch_mm
    # Rounded up, so the spacing is never coarser than asked (the tool check depends on it).
    cols = math.ceil(params.width_mm / pitch - 1e-9) + 1
    rows = math.ceil(params.height_mm / pitch - 1e-9) + 1
    pitch_x, pitch_y = params.width_mm / (cols - 1), params.height_mm / (rows - 1)
    map_x = np.tile((np.linspace(0.0, picture_cols, cols) - 0.5).astype(np.float32), (rows, 1))
    map_y = np.tile((np.linspace(0.0, picture_rows, rows) - 0.5).astype(np.float32)[:, np.newaxis], (1, cols))
    heights = cv2.remap(surface.astype(np.float32), map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Smooth away the facets of the enlargement, then the requested amount.
    sigma_mm = float(np.hypot(0.4 * source_pixel, params.surface_smoothing_mm))
    if sigma_mm > 0.05 * pitch:
        heights = cv2.GaussianBlur(heights, (0, 0), sigma_mm / pitch_x, sigmaY=sigma_mm / pitch_y)
    geometry = panel_geometry(params.shape, params.width_mm, params.height_mm, rows, cols)
    depth = params.relief_depth_mm * (1.0 - _normalize(heights.astype(np.float64), geometry.inside))

    # ---------------------------------------------------------------- 6 edges and tool
    ctx.report(0.50, "Clean edges")
    ctx.check_cancelled()
    depth, edge_level = ease_to_edge(depth, geometry, params)
    ctx.report(0.60, f"Making the surface reachable for the {params.tool_diameter_mm:g} mm tool")
    depth, reach = tool_clean(depth, geometry, pitch_x, pitch_y, params)
    relief_height = float(depth.max())
    normalized = np.clip(1.0 - depth / relief_height, 0.0, 1.0).astype(np.float32)
    normalized[depth == 0.0] = 1.0
    if params.shape is PanelShape.RECTANGLE:
        edge_level = float(np.median(depth[geometry.edge_distance_mm < params.edge_land_mm * 0.8])) \
            if params.edge_land_mm > 2.0 * pitch else edge_level
    elif params.shape is PanelShape.ROUND:
        edge_level = float(np.median(depth[geometry.inside & (geometry.edge_distance_mm < 3.0)]))
    if not reach.reachable:
        notes.append("The finishing tool does not reach the whole surface; see the tool reach figures.")

    ctx.report(0.90, "Pictures")
    heightfield = heightfield_from_array(
        normalized,
        description=f"{description} (photo relief)",
        sha256=sha256,
        extra_notes=(
            ("Relief read from the picture's light and shade (no depth network); "
             if params.shape_source is ShapeSource.SHADING else
             f"Overall shape from {model_name}; fine detail from the picture's shading; ")
            + "edges and tool reach by deterministic geometry.",),
    )
    source_bgr = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    shaded = shaded_picture(normalized, relief_height, pitch)
    diagnostics = {
        "source": source_bgr,
        "depth": cv2.cvtColor((shape * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR),
        "height": fit_picture(cv2.cvtColor((normalized * 255.0).astype(np.uint8), cv2.COLOR_GRAY2BGR)),
        "shaded": shaded,
        "comparison": _comparison(source_bgr, shaded),
    }
    ctx.report(1.0, "Photo relief ready")
    return PhotoReliefResult(
        heightfield=heightfield, relief_height_mm=relief_height, width_mm=params.width_mm,
        height_mm=params.height_mm, output_pitch_mm=max(pitch_x, pitch_y), shape=params.shape, tool_reach=reach,
        source_pixel_mm=source_pixel, edge_level_mm=edge_level, light_direction=light_text_, detail_gain=gain,
        detail_correlation=correlation, model_name=model_name, seconds=time.perf_counter() - started,
        notes=notes, diagnostics=diagnostics)
