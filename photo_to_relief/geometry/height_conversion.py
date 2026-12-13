"""Depth-to-height conversion: normalized height ``h`` in ``[0, 1]`` to model Z in mm.

This is the only place where a unitless height value becomes a physical length. The
mapping is affine, ``Z = z_at_zero + h * span``, with coefficients taken from the
user's parameters. Nothing here infers a physical height from image content.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from photo_to_relief.core.configuration.parameters import BorderLevel, GeometryMode, ReliefParameters
from photo_to_relief.core.errors import ParameterError


@dataclass(frozen=True)
class HeightMapping:
    mode: GeometryMode
    #: Model Z of normalized height 0.
    z_at_zero_mm: float
    #: Signed Z change from normalized height 0 to 1 (negative when carving).
    span_mm: float
    #: Nominal thickness of the solid: the highest Z the mapping can produce.
    total_thickness_mm: float
    #: Z of the uncut reference surface in carving modes, else ``None``.
    reference_surface_z_mm: float | None
    #: Z of the border frame, or ``None`` without a border.
    border_z_mm: float | None
    description: str

    @property
    def z_at_one_mm(self) -> float:
        return self.z_at_zero_mm + self.span_mm

    @property
    def lowest_z_mm(self) -> float:
        """Lowest Z the relief surface can reach (border excluded)."""
        return min(self.z_at_zero_mm, self.z_at_one_mm)

    def to_z(self, normalized: np.ndarray) -> np.ndarray:
        """Convert normalized heights to Z in millimetres (``float64``)."""
        z = np.asarray(normalized, dtype=np.float64) * self.span_mm
        z += self.z_at_zero_mm
        return z


def height_mapping(params: ReliefParameters) -> HeightMapping:
    """Derive the affine height mapping for ``params``."""
    params.validate()
    mode = params.mode
    if mode is GeometryMode.POSITIVE:
        z_zero = params.base_thickness_mm + params.background_elevation_mm
        span = params.relief_height_mm
        total = z_zero + span
        reference: float | None = None
        text = (
            f"Positive relief: Z = {z_zero:g} mm + h x {span:g} mm "
            f"(base {params.base_thickness_mm:g} mm, total thickness {total:g} mm)."
        )
    elif mode is GeometryMode.SOLID:
        total = params.total_thickness_mm
        span = params.relief_height_mm
        z_zero = total - span
        reference = total
        text = (
            f"Solid relief in a {total:g} mm block: Z = {z_zero:g} mm + h x {span:g} mm "
            f"(highest point on the block face, {z_zero:g} mm left under the deepest point)."
        )
    else:
        total = params.total_thickness_mm
        z_zero = total - params.background_depth_mm
        span = -(params.max_cut_depth_mm - params.background_depth_mm)
        reference = total
        text = (
            f"Negative carving into a {total:g} mm block: cut depth = "
            f"{params.background_depth_mm:g} mm + h x {-span:g} mm below the reference "
            f"surface (deepest cut {params.max_cut_depth_mm:g} mm)."
        )

    border_z: float | None = None
    if params.border_width_mm > 0.0:
        if params.border_level is BorderLevel.TOP:
            border_z = total
        elif params.border_level is BorderLevel.BACKGROUND:
            border_z = z_zero
        else:
            custom = params.border_custom_z_mm
            if custom is None or custom <= 0.0:
                raise ParameterError("border_custom_z_mm must be positive.")
            if mode is not GeometryMode.POSITIVE and custom > total:
                raise ParameterError(
                    f"border_custom_z_mm ({custom:g}) is above the block face ({total:g})."
                )
            border_z = custom

    return HeightMapping(
        mode=mode,
        z_at_zero_mm=float(z_zero),
        span_mm=float(span),
        total_thickness_mm=float(total),
        reference_surface_z_mm=None if reference is None else float(reference),
        border_z_mm=border_z,
        description=text,
    )
