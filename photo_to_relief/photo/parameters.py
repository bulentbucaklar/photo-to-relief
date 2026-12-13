"""Parameters of the photograph-to-relief mode. All lengths in millimetres."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from photo_to_relief.cnc.material_profiles import ToolType
from photo_to_relief.core.errors import ParameterError

Point = tuple[float, float]


class PanelShape(str, Enum):
    RECTANGLE = "rectangle"
    #: Circle or oval inscribed in the width x height rectangle.
    ROUND = "round"
    #: Rectangle whose relief sits in a niche with a semicircular head.
    ARCH = "arch"


class ShapeSource(str, Enum):
    #: Overall shape from the depth network, fine detail from shading.
    DEPTH = "depth"
    #: Everything from light and shade; the network is not used. For flat, evenly
    #: coloured wave and line panels, which the network bends into a bowl.
    SHADING = "shading"


def _is_convex_clockwise(corners: tuple[Point, ...]) -> bool:
    """True when the corners turn the same way at every corner, clockwise as seen in the
    picture (y down), with no three of them on one line. Anything else cannot be seen
    head-on by one perspective transform."""
    turns = []
    for index in range(4):
        (ax, ay), (bx, by), (cx, cy) = corners[index], corners[(index + 1) % 4], corners[(index + 2) % 4]
        turns.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    longest = max(math.dist(corners[index], corners[(index + 1) % 4]) for index in range(4))
    return all(math.isfinite(turn) and turn > 1e-9 * longest * longest for turn in turns)


@dataclass(frozen=True)
class PhotoRegion:
    """Where the panel is in the picture, in picture pixels (pixel edges: 0 = left edge)."""

    #: Top left, top right, bottom right, bottom left. Any quadrilateral: perspective is removed.
    corners: tuple[Point, ...] | None = None
    #: Centre x, centre y, radius x, radius y (a disc seen at an angle is an ellipse).
    ellipse: tuple[float, float, float, float] | None = None
    #: Fraction of the panel size to stay inside the given corners (clear of a frame).
    inset: float = 0.0
    #: Polygons covering things in front of the panel; filled from their surroundings.
    masks: tuple[tuple[Point, ...], ...] = ()

    def problems(self, picture_shape: tuple[int, ...] | None = None) -> list[str]:
        found: list[str] = []
        if (self.corners is None) == (self.ellipse is None):
            found.append("The region needs either four corners or an ellipse (exactly one of them).")
            return found
        if self.corners is not None and len(self.corners) != 4:
            found.append(f"The region needs four corners (got {len(self.corners)}).")
            return found
        if self.corners is not None and not _is_convex_clockwise(self.corners):
            found.append(
                "The four corners must form a convex quadrilateral, in the order top left, top right, "
                "bottom right, bottom left.")
        if not (math.isfinite(self.inset) and 0.0 <= self.inset < 0.2):
            found.append(f"inset must be between 0 and 0.2 (got {self.inset}).")
        if self.ellipse is not None and not (self.ellipse[2] > 1.0 and self.ellipse[3] > 1.0):
            found.append("The ellipse radii must be larger than one pixel.")
        if picture_shape is not None:
            rows, cols = picture_shape[:2]
            if self.corners is not None:
                points = list(self.corners)
            else:
                cx, cy, rx, ry = self.ellipse  # type: ignore[misc]
                points = [(cx - rx, cy - ry), (cx + rx, cy + ry)]
            tolerance = 2.0
            if any(not (-tolerance <= x <= cols + tolerance and -tolerance <= y <= rows + tolerance) for x, y in points):
                found.append(f"The region lies outside the picture ({cols} x {rows} px).")
        return found

    def validate(self, picture_shape: tuple[int, ...] | None = None) -> None:
        found = self.problems(picture_shape)
        if found:
            raise ParameterError("Invalid picture region:\n- " + "\n- ".join(found))


@dataclass(frozen=True)
class PhotoReliefParameters:
    #: Finished panel size.
    width_mm: float
    height_mm: float
    shape: PanelShape = PanelShape.RECTANGLE
    #: Deepest cut below the stock face.
    relief_depth_mm: float = 20.0
    #: Finishing tool the surface is made reachable for.
    tool_diameter_mm: float = 6.0
    tool_type: ToolType = ToolType.BALL_NOSE
    #: Spacing of the height samples. ``None``: the coarsest spacing the tool check accepts, at most 1 mm.
    output_pitch_mm: float | None = None

    shape_source: ShapeSource = ShapeSource.DEPTH
    #: ``ShapeSource.SHADING``: direction towards the light in the picture (x right, y down).
    light: Point = (0.0, -1.0)
    #: ``ShapeSource.SHADING``: largest form read from shading, as a fraction of the shorter side.
    shading_scale: float = 0.04

    #: Polynomial order of the ground removed from the depth estimate (1 = tilt only,
    #: 4 = also the bowl or dome the network adds to a flat panel).
    ground_order: int = 4
    #: How strongly every part of the panel gets its share of the cut depth (0 = heights
    #: as estimated, 1 = fully equalized), over windows of ``contrast_window`` x shorter side.
    local_contrast: float = 1.0
    contrast_window: float = 0.12
    #: Keeps plain areas plain when the contrast is equalized (share of the typical local range).
    contrast_floor: float = 0.35
    #: Cleaning of the surface before it is scaled to millimetres: grain off the plain areas,
    #: lines smoothed along their own direction (0 = off, 1 = normal, 2 = strong).
    clean_strength: float = 1.0

    #: How much of the detail read from the picture's shading is added (0 = depth estimate only).
    detail_strength: float = 1.0
    #: Size below which detail comes from shading instead of the depth estimate, as a fraction
    #: of the panel's shorter side.
    detail_scale: float = 0.015
    #: Tone curve of the heights: below 1 lifts the low areas, above 1 flattens them.
    gamma: float = 1.0
    #: Gaussian smoothing of the finished surface. ``None``: a quarter of the tool radius.
    smoothing_mm: float | None = None

    #: Frameless clean edge: the outline ends flat for ``edge_land_mm``, the relief eases in
    #: over ``edge_blend_mm``, at the typical level found within ``edge_band_mm`` of the outline.
    edge_land_mm: float = 5.0
    edge_blend_mm: float = 35.0
    edge_band_mm: float = 150.0

    max_output_samples: int = 16_000_000

    @property
    def pitch_mm(self) -> float:
        if self.output_pitch_mm is not None:
            return self.output_pitch_mm
        return min(1.0, self.tool_diameter_mm / 8.0)

    @property
    def surface_smoothing_mm(self) -> float:
        return self.tool_diameter_mm / 8.0 if self.smoothing_mm is None else self.smoothing_mm

    def problems(self) -> list[str]:
        found: list[str] = []
        for name in ("width_mm", "height_mm", "relief_depth_mm", "tool_diameter_mm", "gamma", "detail_scale",
                     "shading_scale", "contrast_window"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                found.append(f"{name} must be a positive number (got {value}).")
        for name in ("detail_strength", "edge_land_mm", "edge_blend_mm", "edge_band_mm", "contrast_floor",
                     "clean_strength"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                found.append(f"{name} must be zero or positive (got {value}).")
        if not 0.0 <= self.local_contrast <= 1.0:
            found.append(f"local_contrast must be between 0 and 1 (got {self.local_contrast}).")
        if not 1 <= self.ground_order <= 6:
            found.append(f"ground_order must be between 1 and 6 (got {self.ground_order}).")
        if not math.hypot(*self.light) > 0.0:
            found.append("light must be a direction, not (0, 0).")
        if self.output_pitch_mm is not None and not (math.isfinite(self.output_pitch_mm) and self.output_pitch_mm > 0.0):
            found.append(f"output_pitch_mm must be positive when set (got {self.output_pitch_mm}).")
        if self.smoothing_mm is not None and not (math.isfinite(self.smoothing_mm) and self.smoothing_mm >= 0.0):
            found.append(f"smoothing_mm must be zero or positive when set (got {self.smoothing_mm}).")
        if not found:
            samples = (self.width_mm / self.pitch_mm + 1.0) * (self.height_mm / self.pitch_mm + 1.0)
            if samples > self.max_output_samples:
                found.append(
                    f"A {self.width_mm:g} x {self.height_mm:g} mm panel at {self.pitch_mm:g} mm spacing needs "
                    f"{samples / 1e6:.1f} million samples (limit {self.max_output_samples / 1e6:g} million).")
        return found

    def validate(self) -> None:
        found = self.problems()
        if found:
            raise ParameterError("Invalid photo relief parameters:\n- " + "\n- ".join(found))

    def with_changes(self, **changes: Any) -> PhotoReliefParameters:
        return replace(self, **changes)
