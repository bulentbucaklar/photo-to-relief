"""User-controlled relief parameters.

Vocabulary (kept strictly separate, see docs/GEOMETRY_CONVENTIONS.md):

* **relief height**: vertical distance between normalized height 0 and 1 on the model;
* **base thickness**: solid material under the lowest relief point (positive mode);
* **total thickness**: thickness of the finished solid measured from its flat back;
* **stock thickness**: thickness of the raw board. It belongs to the material profile
  (:mod:`photo_to_relief.cnc.material_profiles`), never to the model.

Every length is in millimetres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from photo_to_relief.core.configuration.serialization import from_plain, to_plain
from photo_to_relief.core.errors import ParameterError


class GeometryMode(str, Enum):
    """The three geometry workflows. All yield a closed solid with a flat back at Z = 0."""

    #: Raised relief on a base: Z = base + background_elevation + h * relief_height.
    POSITIVE = "positive"
    #: Carving into a block: Z = total - (background_depth + h * (max_cut - background_depth)).
    NEGATIVE = "negative"
    #: Relief fitted inside a block of fixed thickness: Z = total - (1 - h) * relief_height.
    SOLID = "solid"


class MeshQuality(str, Enum):
    #: One mesh vertex per source sample. No resampling. Default for final output.
    SOURCE = "source"
    #: Vertex spacing chosen in millimetres (resamples the height map).
    TARGET_PITCH = "target_pitch"
    #: Triangle budget for fast preview. Never used implicitly for export.
    PREVIEW = "preview"


class DiagonalMode(str, Enum):
    #: Split each grid quad along the diagonal with the smaller height difference.
    ADAPTIVE = "adaptive"
    #: Always split along the same diagonal.
    FIXED = "fixed"


class BorderLevel(str, Enum):
    #: Border at the highest level of the model (uncut surface in carving modes).
    TOP = "top"
    #: Border at the level of normalized height 0.
    BACKGROUND = "background"
    #: Border at ``border_custom_z_mm`` above the flat back.
    CUSTOM = "custom"


@dataclass(frozen=True)
class HeightAdjustments:
    """Tone mapping applied to normalized heights before conversion to millimetres.

    Order: input levels, gamma, output levels, then inversion.
    """

    invert: bool = False
    in_black: float = 0.0
    in_white: float = 1.0
    gamma: float = 1.0
    out_black: float = 0.0
    out_white: float = 1.0

    @property
    def is_identity(self) -> bool:
        return self == HeightAdjustments()

    def problems(self) -> list[str]:
        found: list[str] = []
        for name in ("in_black", "in_white", "out_black", "out_white"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 <= value <= 1.0):
                found.append(f"{name} must be between 0 and 1 (got {value}).")
        if not self.in_black < self.in_white:
            found.append("in_black must be lower than in_white.")
        if not (math.isfinite(self.gamma) and self.gamma > 0.0):
            found.append(f"gamma must be positive (got {self.gamma}).")
        return found


@dataclass(frozen=True)
class ReliefParameters:
    """Everything that determines the generated geometry besides the height map itself."""

    #: Overall model width along X, border included.
    width_mm: float = 300.0
    #: Overall model height along Y, border included. ``None`` keeps the image aspect ratio.
    height_mm: float | None = None

    #: Default: relief inside a block as thick as the default stock (36 mm MDF), so the
    #: default parameters and the default material profile agree with each other.
    mode: GeometryMode = GeometryMode.SOLID

    #: POSITIVE and SOLID: vertical span between normalized height 0 and 1.
    relief_height_mm: float = 10.0
    #: POSITIVE: solid slab under the relief.
    base_thickness_mm: float = 5.0
    #: POSITIVE: extra elevation of normalized height 0 above the slab.
    background_elevation_mm: float = 0.0

    #: SOLID and NEGATIVE: thickness of the block; its top face is the reference surface.
    total_thickness_mm: float = 36.0
    #: NEGATIVE: cut depth at normalized height 1.
    max_cut_depth_mm: float = 10.0
    #: NEGATIVE: cut depth at normalized height 0.
    background_depth_mm: float = 0.0

    #: Flat frame around the relief, inside the overall dimensions. 0 disables it.
    border_width_mm: float = 0.0
    border_level: BorderLevel = BorderLevel.TOP
    border_custom_z_mm: float | None = None

    mesh_quality: MeshQuality = MeshQuality.SOURCE
    #: TARGET_PITCH: vertex spacing.
    target_pitch_mm: float | None = None
    #: PREVIEW: upper bound for the triangle count of the top surface.
    preview_max_triangles: int = 2_000_000
    diagonal: DiagonalMode = DiagonalMode.ADAPTIVE

    #: Gaussian smoothing of the height surface, standard deviation in millimetres. 0 = off.
    smoothing_sigma_mm: float = 0.0
    adjustments: HeightAdjustments = field(default_factory=HeightAdjustments)

    #: Refuse generation when the estimated working memory exceeds this. ``None`` = automatic.
    max_memory_bytes: int | None = None

    # ------------------------------------------------------------------ validation

    def problems(self) -> list[str]:
        """Return every reason these parameters cannot produce a valid solid."""
        found: list[str] = []

        def positive(name: str, value: float | None) -> None:
            if value is None or not math.isfinite(value) or value <= 0.0:
                found.append(f"{name} must be a positive number of millimetres (got {value}).")

        def non_negative(name: str, value: float) -> None:
            if not math.isfinite(value) or value < 0.0:
                found.append(f"{name} must be zero or positive (got {value}).")

        positive("width_mm", self.width_mm)
        if self.height_mm is not None:
            positive("height_mm", self.height_mm)

        if self.mode is GeometryMode.POSITIVE:
            positive("relief_height_mm", self.relief_height_mm)
            non_negative("base_thickness_mm", self.base_thickness_mm)
            non_negative("background_elevation_mm", self.background_elevation_mm)
            if (
                math.isfinite(self.base_thickness_mm)
                and math.isfinite(self.background_elevation_mm)
                and self.base_thickness_mm + self.background_elevation_mm <= 0.0
            ):
                found.append(
                    "base_thickness_mm + background_elevation_mm must be greater than 0: "
                    "a closed solid needs material under the lowest relief point."
                )
        elif self.mode is GeometryMode.SOLID:
            positive("relief_height_mm", self.relief_height_mm)
            positive("total_thickness_mm", self.total_thickness_mm)
            if self.relief_height_mm >= self.total_thickness_mm:
                found.append(
                    f"relief_height_mm ({self.relief_height_mm}) must be smaller than "
                    f"total_thickness_mm ({self.total_thickness_mm})."
                )
        else:
            positive("total_thickness_mm", self.total_thickness_mm)
            positive("max_cut_depth_mm", self.max_cut_depth_mm)
            non_negative("background_depth_mm", self.background_depth_mm)
            if self.max_cut_depth_mm >= self.total_thickness_mm:
                found.append(
                    f"max_cut_depth_mm ({self.max_cut_depth_mm}) must be smaller than "
                    f"total_thickness_mm ({self.total_thickness_mm}): the cut would pass "
                    "through the block."
                )
            if self.background_depth_mm > self.max_cut_depth_mm:
                found.append("background_depth_mm must not exceed max_cut_depth_mm.")

        non_negative("border_width_mm", self.border_width_mm)
        if self.border_width_mm > 0.0:
            smallest = self.width_mm if self.height_mm is None else min(self.width_mm, self.height_mm)
            if math.isfinite(smallest) and 2.0 * self.border_width_mm >= smallest:
                found.append("border_width_mm leaves no room for the relief.")
            if self.border_level is BorderLevel.CUSTOM:
                positive("border_custom_z_mm", self.border_custom_z_mm)

        if self.mesh_quality is MeshQuality.TARGET_PITCH:
            positive("target_pitch_mm", self.target_pitch_mm)
        if self.preview_max_triangles < 2:
            found.append("preview_max_triangles must be at least 2.")
        non_negative("smoothing_sigma_mm", self.smoothing_sigma_mm)
        if self.max_memory_bytes is not None and self.max_memory_bytes <= 0:
            found.append("max_memory_bytes must be positive when set.")
        found.extend(self.adjustments.problems())
        return found

    def validate(self) -> None:
        found = self.problems()
        if found:
            raise ParameterError("Invalid relief parameters:\n- " + "\n- ".join(found))

    # ------------------------------------------------------------------ helpers

    def with_changes(self, **changes: Any) -> ReliefParameters:
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)

    @classmethod
    def from_dict(cls, data: Any) -> ReliefParameters:
        return from_plain(cls, data)
