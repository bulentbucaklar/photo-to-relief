"""CNC checks against the material profile.

Implemented: stock, depth and remaining-material limits; surface slope and
mesh-pitch figures; tool reach (the material a round tool cannot remove from
valleys, grooves and internal corners narrower than itself, see ``tool_reach``).

Not implemented yet: minimum feature size of raised detail, thin walls, small
protrusions and deep cavities versus tool length. They are listed in
:attr:`CncReport.not_evaluated` so that a report can never read as "manufacturable"
while those analyses are missing.

Machining model: the flat back of the model rests on the back of the board and the
tool works from the top face downward. At every point the cut depth is
``stock_thickness - Z`` and the material left is ``Z``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photo_to_relief.cnc.material_profiles import MaterialProfile
from photo_to_relief.cnc.tool_reach import ToolReachReport, analyse_tool_reach
from photo_to_relief.core.severity import Severity

#: Comparison slack for limits, far below any machining tolerance.
LIMIT_TOLERANCE_MM = 1e-6
#: Slopes steeper than this are counted as steep walls.
STEEP_SLOPE_DEGREES = 75.0

#: Tool reach needs at least this many samples across the tool radius to mean anything.
MIN_SAMPLES_PER_TOOL_RADIUS = 4.0
REACH_NOT_EVALUATED = "tool reach in grooves and internal corners (mesh spacing too coarse for this tool)"

PENDING_ANALYSES: tuple[str, ...] = (
    "minimum size of raised detail",
    "thin walls",
    "small protrusions",
    "deep cavities versus tool length",
)


@dataclass(frozen=True)
class CncFinding:
    code: str
    severity: Severity
    message: str
    value_mm: float | None = None
    limit_mm: float | None = None


@dataclass
class CncReport:
    material: MaterialProfile
    #: Highest point of the model above its flat back.
    model_thickness_mm: float
    #: Lowest point of the top surface = material left at the deepest cut.
    remaining_thickness_mm: float
    #: Deepest cut below the top face of the stock.
    required_depth_mm: float
    #: Stock removed above the highest point of the model.
    facing_allowance_mm: float
    max_slope_degrees: float
    #: Fraction of the plan area steeper than :data:`STEEP_SLOPE_DEGREES`.
    steep_area_fraction: float
    pitch_x_mm: float
    pitch_y_mm: float
    findings: list[CncFinding] = field(default_factory=list)
    not_evaluated: tuple[str, ...] = PENDING_ANALYSES
    #: Material the finishing tool cannot remove; ``None`` when the mesh is too coarse to tell.
    tool_reach: ToolReachReport | None = None

    @property
    def material_limits_ok(self) -> bool:
        return not any(finding.severity is Severity.ERROR for finding in self.findings)

    @property
    def has_warnings(self) -> bool:
        return any(finding.severity is Severity.WARNING for finding in self.findings)

    @property
    def fully_evaluated(self) -> bool:
        return not self.not_evaluated

    def summary_lines(self) -> list[str]:
        lines = [
            f"Material: {self.material.name}, stock {self.material.stock_thickness_mm:g} mm, "
            f"{self.material.machine_type}",
            f"Material limits: {'OK' if self.material_limits_ok else 'VIOLATED'}",
            f"  model thickness {self.model_thickness_mm:.3f} mm, deepest cut "
            f"{self.required_depth_mm:.3f} mm, material left {self.remaining_thickness_mm:.3f} mm",
            f"  steepest slope {self.max_slope_degrees:.1f} deg, "
            f"{self.steep_area_fraction * 100.0:.2f} % of area steeper than "
            f"{STEEP_SLOPE_DEGREES:g} deg",
        ]
        if self.tool_reach is not None:
            reach = self.tool_reach
            lines.append(
                f"  tool reach: dia {reach.tool_diameter_mm:g} mm {reach.tool_type.value}, largest uncut "
                f"remainder {reach.max_uncut_mm:.3f} mm, {reach.uncut_fraction * 100.0:.2f} % of the area above "
                f"{reach.tolerance_mm:g} mm")
        for finding in self.findings:
            lines.append(f"  {finding.severity.value.upper()}: {finding.message}")
        if self.not_evaluated:
            lines.append(
                "Estimated manufacturability: NOT FULLY EVALUATED. Pending analyses: "
                + "; ".join(self.not_evaluated) + "."
            )
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "material": self.material.to_dict(),
            "material_limits_ok": self.material_limits_ok,
            "fully_evaluated": self.fully_evaluated,
            "model_thickness_mm": self.model_thickness_mm,
            "remaining_thickness_mm": self.remaining_thickness_mm,
            "required_depth_mm": self.required_depth_mm,
            "facing_allowance_mm": self.facing_allowance_mm,
            "max_slope_degrees": self.max_slope_degrees,
            "steep_area_fraction": self.steep_area_fraction,
            "pitch_x_mm": self.pitch_x_mm,
            "pitch_y_mm": self.pitch_y_mm,
            "findings": [
                {
                    "code": f.code,
                    "severity": f.severity.value,
                    "message": f.message,
                    "value_mm": f.value_mm,
                    "limit_mm": f.limit_mm,
                }
                for f in self.findings
            ],
            "not_evaluated": list(self.not_evaluated),
            "tool_reach": None if self.tool_reach is None else {
                "tool_diameter_mm": self.tool_reach.tool_diameter_mm,
                "tool_type": self.tool_reach.tool_type.value,
                "max_uncut_mm": self.tool_reach.max_uncut_mm,
                "uncut_fraction": self.tool_reach.uncut_fraction,
                "tolerance_mm": self.tool_reach.tolerance_mm,
                "analysed_pitch_mm": self.tool_reach.analysed_pitch_mm,
                "reachable": self.tool_reach.reachable,
            },
        }


def surface_slope(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, chunk_rows: int = 512) -> tuple[float, float]:
    """Steepest cell slope in degrees and the plan-area fraction above the steep limit."""
    dx = np.diff(xs)[np.newaxis, :]
    dy = -np.diff(ys)
    steep_tangent = math.tan(math.radians(STEEP_SLOPE_DEGREES))
    max_tangent = 0.0
    steep_area = 0.0
    total_area = float(dx.sum() * dy.sum())
    for start in range(0, z.shape[0] - 1, chunk_rows):
        stop = min(start + chunk_rows, z.shape[0] - 1)
        block = z[start : stop + 1]
        step_y = dy[start:stop, np.newaxis]
        grad_x = ((block[:-1, 1:] - block[:-1, :-1]) + (block[1:, 1:] - block[1:, :-1])) / (2.0 * dx)
        grad_y = ((block[:-1, :-1] - block[1:, :-1]) + (block[:-1, 1:] - block[1:, 1:])) / (2.0 * step_y)
        tangent = np.hypot(grad_x, grad_y)
        max_tangent = max(max_tangent, float(tangent.max()))
        steep_area += float(((tangent > steep_tangent) * (dx * step_y)).sum())
    fraction = steep_area / total_area if total_area > 0.0 else 0.0
    return math.degrees(math.atan(max_tangent)), fraction


def check_material_limits(
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: np.ndarray,
    material: MaterialProfile,
) -> CncReport:
    """Compare a top surface (Z above the flat back, in mm) with the material profile."""
    material.validate()
    highest = float(z_top.max())
    lowest = float(z_top.min())
    stock = material.stock_thickness_mm
    required_depth = stock - lowest
    max_slope, steep_fraction = surface_slope(xs, ys, z_top)
    pitch_x = float(np.diff(xs).max())
    pitch_y = float((-np.diff(ys)).max())

    report = CncReport(
        material=material,
        model_thickness_mm=highest,
        remaining_thickness_mm=lowest,
        required_depth_mm=required_depth,
        facing_allowance_mm=stock - highest,
        max_slope_degrees=max_slope,
        steep_area_fraction=steep_fraction,
        pitch_x_mm=pitch_x,
        pitch_y_mm=pitch_y,
    )
    add = report.findings.append
    tol = LIMIT_TOLERANCE_MM

    if highest > stock + tol:
        add(CncFinding(
            "model_exceeds_stock", Severity.ERROR,
            f"The model is {highest:.3f} mm thick but the stock is only {stock:g} mm.",
            highest, stock))
    elif highest < stock - tol:
        add(CncFinding(
            "facing_required", Severity.INFO,
            f"The highest point of the model is {stock - highest:.3f} mm below the stock face; "
            "that layer is machined away over the whole area.",
            stock - highest, None))

    if required_depth > material.max_machining_depth_mm + tol:
        add(CncFinding(
            "depth_exceeds_limit", Severity.ERROR,
            f"The deepest cut is {required_depth:.3f} mm; the maximum machining depth is "
            f"{material.max_machining_depth_mm:g} mm.",
            required_depth, material.max_machining_depth_mm))

    minimum = material.min_remaining_thickness_mm
    if lowest < minimum - tol:
        add(CncFinding(
            "remaining_too_thin", Severity.ERROR,
            f"Only {lowest:.3f} mm of material is left under the deepest cut; the minimum "
            f"remaining thickness is {minimum:g} mm.",
            lowest, minimum))
    elif lowest < minimum + material.safe_margin_mm - tol:
        add(CncFinding(
            "remaining_within_margin", Severity.WARNING,
            f"{lowest:.3f} mm of material is left under the deepest cut: above the minimum "
            f"({minimum:g} mm) but inside the {material.safe_margin_mm:g} mm safety margin.",
            lowest, minimum + material.safe_margin_mm))

    coarsest = max(pitch_x, pitch_y)
    if coarsest > material.tool_diameter_mm + tol:
        add(CncFinding(
            "mesh_coarser_than_tool", Severity.WARNING,
            f"Vertex spacing ({coarsest:.3f} mm) is larger than the tool diameter "
            f"({material.tool_diameter_mm:g} mm): facets may be visible on the part.",
            coarsest, material.tool_diameter_mm))
    else:
        add(CncFinding(
            "mesh_pitch", Severity.INFO,
            f"Vertex spacing {pitch_x:.4f} x {pitch_y:.4f} mm; tool diameter "
            f"{material.tool_diameter_mm:g} mm ({material.tool_type.value}). Detail finer than "
            "the tool cannot be cut; that analysis is pending.",
            coarsest, material.tool_diameter_mm))

    tool_radius = material.tool_diameter_mm / 2.0
    if coarsest * MIN_SAMPLES_PER_TOOL_RADIUS <= tool_radius + tol:
        reach = analyse_tool_reach(
            z_top, float(np.median(np.diff(xs))), float(np.median(-np.diff(ys))),
            material.tool_diameter_mm, material.tool_type)
        report.tool_reach = reach
        if reach.reachable:
            add(CncFinding(
                "tool_reach", Severity.INFO,
                f"A dia {material.tool_diameter_mm:g} mm {material.tool_type.value} reaches the whole "
                f"surface (largest uncut remainder {reach.max_uncut_mm:.3f} mm).",
                reach.max_uncut_mm, reach.tolerance_mm))
        else:
            add(CncFinding(
                "tool_cannot_reach", Severity.WARNING,
                f"A dia {material.tool_diameter_mm:g} mm {material.tool_type.value} cannot reach "
                f"{reach.uncut_fraction * 100.0:.1f} % of the surface: up to {reach.max_uncut_mm:.2f} mm of "
                "material remains in valleys, grooves and internal corners narrower than the tool.",
                reach.max_uncut_mm, reach.tolerance_mm))
    else:
        report.not_evaluated = (REACH_NOT_EVALUATED, *report.not_evaluated)

    if steep_fraction > 0.0:
        add(CncFinding(
            "steep_slopes", Severity.INFO,
            f"{steep_fraction * 100.0:.2f} % of the area is steeper than "
            f"{STEEP_SLOPE_DEGREES:g} degrees (steepest {max_slope:.1f} degrees). Steep walls "
            "depend on tool shape and reach.",
            None, None))
    return report
