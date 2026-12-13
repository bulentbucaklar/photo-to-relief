"""The inspection report shown before export.

Three separate verdicts, never merged into one "OK":

1. **Mesh validity**: is the triangle mesh a closed, manifold, consistently oriented
   solid?
2. **Geometric quality**: is the mesh a faithful, well-conditioned representation of
   the height map at the requested size?
3. **Estimated CNC manufacturability**: does it respect the material limits, and
   which machining analyses have not been run yet?

A watertight mesh can fail 3, and a mesh that passes 1 and 2 is not thereby
machinable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from photo_to_relief import LENGTH_UNIT, __version__
from photo_to_relief.cnc.material_profiles import MaterialProfile
from photo_to_relief.cnc.validation import CncReport, check_material_limits
from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.core.severity import Severity
from photo_to_relief.geometry.relief_builder import ReliefModel
from photo_to_relief.mesh.analysis import top_surface_volume
from photo_to_relief.mesh.validation import MeshValidationReport, validate_mesh

#: Warn when the vertex spacing is fewer than this many float32 steps (STL precision).
MIN_FLOAT32_HEADROOM = 64.0
#: Relative difference between mesh volume and the independent grid integration above
#: which a warning is raised. Curvature inside cells explains differences far below this.
VOLUME_CROSS_CHECK_TOLERANCE = 1e-3


@dataclass(frozen=True)
class QualityFinding:
    severity: Severity
    message: str


@dataclass
class GeometryQualityReport:
    pitch_x_mm: float
    pitch_y_mm: float
    source_pitch_x_mm: float
    source_pitch_y_mm: float
    resampled: bool
    upsampled: bool
    min_triangle_area_mm2: float | None
    #: Smallest vertex spacing divided by the float32 step at the largest coordinate.
    float32_headroom: float
    #: Mesh volume vs. independent integration of the height grid (relative difference).
    volume_cross_check: float | None
    findings: list[QualityFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f.severity in (Severity.WARNING, Severity.ERROR) for f in self.findings)

    def summary_lines(self) -> list[str]:
        lines = [
            f"Geometric quality: {'OK' if self.ok else 'SEE WARNINGS'}",
            f"  vertex spacing {self.pitch_x_mm:.5f} x {self.pitch_y_mm:.5f} mm "
            f"(height map sample spacing {self.source_pitch_x_mm:.5f} x "
            f"{self.source_pitch_y_mm:.5f} mm)",
            f"  resampled: {'yes' if self.resampled else 'no (one vertex per sample)'}",
        ]
        if self.min_triangle_area_mm2 is not None:
            lines.append(f"  smallest triangle {self.min_triangle_area_mm2:.3e} mm^2")
        if self.volume_cross_check is not None:
            lines.append(
                f"  volume cross-check (mesh vs. grid integration): relative difference "
                f"{self.volume_cross_check:.2e}"
            )
        lines.append(f"  float32 headroom for STL: {self.float32_headroom:,.0f} steps per vertex spacing")
        for finding in self.findings:
            lines.append(f"  {finding.severity.value.upper()}: {finding.message}")
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "pitch_x_mm": self.pitch_x_mm,
            "pitch_y_mm": self.pitch_y_mm,
            "source_pitch_x_mm": self.source_pitch_x_mm,
            "source_pitch_y_mm": self.source_pitch_y_mm,
            "resampled": self.resampled,
            "upsampled": self.upsampled,
            "min_triangle_area_mm2": self.min_triangle_area_mm2,
            "float32_headroom": self.float32_headroom,
            "volume_cross_check": self.volume_cross_check,
            "findings": [{"severity": f.severity.value, "message": f.message} for f in self.findings],
        }


@dataclass
class InspectionReport:
    #: Overall size requested by the user.
    requested_width_mm: float
    requested_height_mm: float
    mode: str
    mapping_description: str
    source_description: str
    source_bit_depth: int
    source_size_px: tuple[int, int]
    mesh_sha256: str
    mesh: MeshValidationReport
    quality: GeometryQualityReport
    cnc: CncReport
    notes: tuple[str, ...] = ()

    @property
    def mesh_valid(self) -> bool:
        return self.mesh.is_valid

    @property
    def export_allowed(self) -> bool:
        """Export needs a valid mesh. CNC findings do not block it; they must be read."""
        return self.mesh.is_valid

    def verdict_lines(self) -> list[str]:
        if not self.cnc.material_limits_ok:
            cnc = "MATERIAL LIMITS VIOLATED"
        elif self.cnc.fully_evaluated:
            cnc = "material limits OK"
        else:
            cnc = "material limits OK; NOT FULLY EVALUATED (further machining analyses pending)"
        return [
            f"1. Mesh validity: {'VALID' if self.mesh.is_valid else 'INVALID'}",
            f"2. Geometric quality: {'OK' if self.quality.ok else 'WARNINGS'}",
            f"3. Estimated CNC manufacturability: {cnc}",
        ]

    def to_text(self) -> str:
        dims = self.mesh.dimensions
        lines = [
            f"PHOTO-TO-RELIEF {__version__} INSPECTION REPORT (all lengths in {LENGTH_UNIT})",
            f"Source: {self.source_description}, {self.source_size_px[0]} x "
            f"{self.source_size_px[1]} px, {self.source_bit_depth}-bit",
            f"Requested size: {self.requested_width_mm:g} x {self.requested_height_mm:g} mm",
            f"Model bounding box: {dims[0]:.4f} x {dims[1]:.4f} x {dims[2]:.4f} mm",
            f"Mode: {self.mode}. {self.mapping_description}",
            f"Geometry fingerprint (SHA-256): {self.mesh_sha256}",
            "",
            *self.verdict_lines(),
            "",
            *self.mesh.summary_lines(),
            "",
            *self.quality.summary_lines(),
            "",
            *self.cnc.summary_lines(),
        ]
        if self.notes:
            lines += ["", "Notes:"] + [f"  - {note}" for note in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_version": __version__,
            "unit": LENGTH_UNIT,
            "requested_width_mm": self.requested_width_mm,
            "requested_height_mm": self.requested_height_mm,
            "mode": self.mode,
            "mapping": self.mapping_description,
            "source": {
                "description": self.source_description,
                "bit_depth": self.source_bit_depth,
                "size_px": list(self.source_size_px),
            },
            "mesh_sha256": self.mesh_sha256,
            "verdicts": self.verdict_lines(),
            "export_allowed": self.export_allowed,
            "mesh": self.mesh.to_dict(),
            "quality": self.quality.to_dict(),
            "cnc": self.cnc.to_dict(),
            "notes": list(self.notes),
        }


def assess_quality(model: ReliefModel, mesh_report: MeshValidationReport) -> GeometryQualityReport:
    plan = model.plan
    smallest_pitch = float(min(np.diff(model.axes.xs).min(), (-np.diff(model.axes.ys)).min()))
    largest = float(np.abs(model.mesh.vertices).max())
    headroom = smallest_pitch / float(np.spacing(np.float32(largest)))

    cross_check: float | None = None
    if mesh_report.volume_mm3 is not None and mesh_report.volume_mm3 > 0.0:
        reference = top_surface_volume(model.axes.xs, model.axes.ys, model.z_top)
        cross_check = abs(mesh_report.volume_mm3 - reference) / reference

    report = GeometryQualityReport(
        pitch_x_mm=plan.pitch_x_mm,
        pitch_y_mm=plan.pitch_y_mm,
        source_pitch_x_mm=plan.source_pitch_x_mm,
        source_pitch_y_mm=plan.source_pitch_y_mm,
        resampled=plan.resampled,
        upsampled=plan.upsampled,
        min_triangle_area_mm2=mesh_report.min_face_area_mm2,
        float32_headroom=headroom,
        volume_cross_check=cross_check,
    )
    add = report.findings.append
    if headroom < MIN_FLOAT32_HEADROOM:
        add(QualityFinding(
            Severity.WARNING,
            f"Vertex spacing ({smallest_pitch:.2e} mm) is only {headroom:.0f} float32 steps at "
            f"this model size: STL (32-bit) may merge neighbouring vertices."))
    if plan.upsampled:
        add(QualityFinding(
            Severity.WARNING,
            "The mesh is finer than the height map. Interpolated vertices add file size, not detail."))
    elif plan.resampled:
        add(QualityFinding(
            Severity.WARNING,
            "The mesh is coarser than the height map: source detail below the vertex spacing "
            "is not represented."))
    if not model.aspect_preserved:
        add(QualityFinding(
            Severity.INFO,
            "Width and height were scaled independently: the image proportions are changed on purpose."))
    anisotropy = abs(plan.pitch_x_mm - plan.pitch_y_mm) / max(plan.pitch_x_mm, plan.pitch_y_mm)
    if model.aspect_preserved and anisotropy > 1e-12:
        add(QualityFinding(
            Severity.INFO,
            f"Sample spacing differs by {anisotropy * 100.0:.4f} % between X and Y because "
            "samples sit on the model edges (see docs/GEOMETRY_CONVENTIONS.md)."))
    if cross_check is not None and cross_check > VOLUME_CROSS_CHECK_TOLERANCE:
        add(QualityFinding(
            Severity.WARNING,
            f"Mesh volume differs from the independent grid integration by {cross_check:.2e} "
            "(relative). Small differences come from curvature inside grid cells; this one is "
            "large enough to inspect the surface."))
    return report


def inspect_model(
    model: ReliefModel,
    material: MaterialProfile,
    *,
    ctx: TaskContext | None = None,
) -> InspectionReport:
    """Run mesh validation, quality assessment and material checks on a generated model."""
    ctx = ctx or null_context()
    lowest = float(model.z_top.min())
    guarantee = (
        "single-valued height grid on strictly increasing X/Y coordinates, vertical side "
        f"walls, flat back; lowest surface point {lowest:.6g} mm above the back"
    )
    mesh_report = validate_mesh(model.mesh, ctx=ctx.subrange(0.0, 0.85), structural_guarantee=guarantee)
    ctx.report(0.85, "Assessing geometric quality")
    quality = assess_quality(model, mesh_report)
    ctx.report(0.9, "Checking material limits")
    cnc = check_material_limits(model.axes.xs, model.axes.ys, model.z_top, material)
    ctx.report(0.97, "Fingerprinting geometry")
    report = InspectionReport(
        requested_width_mm=model.width_mm,
        requested_height_mm=model.height_mm,
        mode=model.params.mode.value,
        mapping_description=model.mapping.description,
        source_description=model.source.description,
        source_bit_depth=model.source.bit_depth,
        source_size_px=(model.source.width_px, model.source.height_px),
        mesh_sha256=model.mesh.content_hash(),
        mesh=mesh_report,
        quality=quality,
        cnc=cnc,
        notes=model.notes,
    )
    ctx.report(1.0, "Inspection finished")
    return report
