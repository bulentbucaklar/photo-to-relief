"""End-to-end operations used by the UI, the CLI and the tests.

``generate_relief``: height field + parameters -> model + inspection report.
``export_stl``: model -> STL on disk -> reopened and verified.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile
from photo_to_relief.core.configuration.parameters import MeshQuality, ReliefParameters
from photo_to_relief.core.errors import ExportError
from photo_to_relief.core.logging_setup import get_logger
from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.exporters.stl_exporter import StlWriteInfo, write_ascii_stl, write_binary_stl
from photo_to_relief.exporters.verification import (
    ExportVerification,
    VerificationLevel,
    verify_stl_export,
)
from photo_to_relief.geometry.relief_builder import ReliefModel, build_relief
from photo_to_relief.heightmap.heightfield import HeightField
from photo_to_relief.pipeline.inspection import InspectionReport, inspect_model

log = get_logger(__name__)


@dataclass(eq=False)
class ReliefResult:
    model: ReliefModel
    inspection: InspectionReport


@dataclass(eq=False)
class ExportReport:
    write: StlWriteInfo
    verification: ExportVerification
    mesh_sha256: str
    timestamp_utc: str

    @property
    def verified(self) -> bool:
        return self.verification.passed

    def summary_lines(self) -> list[str]:
        return self.verification.summary_lines()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.write.path),
            "format": self.write.file_format,
            "triangle_count": self.write.triangle_count,
            "file_bytes": self.write.file_bytes,
            "mesh_sha256": self.mesh_sha256,
            "timestamp_utc": self.timestamp_utc,
            "verified": self.verified,
            "verification": self.verification.to_dict(),
        }


def generate_relief(
    heightfield: HeightField,
    params: ReliefParameters,
    material: MaterialProfile = MDF_36,
    *,
    ctx: TaskContext | None = None,
) -> ReliefResult:
    """Build the solid and inspect it. The inspection never alters the model."""
    ctx = ctx or null_context()
    model = build_relief(heightfield, params, ctx=ctx.subrange(0.0, 0.45))
    log.info(
        "Generated %s relief: %d vertices, %d triangles in %.2f s",
        params.mode.value, model.mesh.n_vertices, model.mesh.n_faces, model.generation_seconds,
    )
    inspection = inspect_model(model, material, ctx=ctx.subrange(0.45, 1.0))
    for line in inspection.verdict_lines():
        log.info(line)
    return ReliefResult(model=model, inspection=inspection)


def export_stl(
    result: ReliefResult,
    path: str | os.PathLike[str],
    *,
    ascii_format: bool = False,
    level: VerificationLevel = VerificationLevel.FULL,
    allow_invalid: bool = False,
    allow_preview: bool = False,
    ctx: TaskContext | None = None,
) -> ExportReport:
    """Write the model to STL, reopen the file and verify it.

    Refuses to export a mesh that failed validation, or a preview-resolution mesh,
    unless explicitly allowed. The model is written as it is: no scaling, no repair.
    Check :attr:`ExportReport.verified`; a written file is not yet a verified file.
    """
    ctx = ctx or null_context()
    if not result.inspection.export_allowed and not allow_invalid:
        failed = ", ".join(check.name for check in result.inspection.mesh.failed_checks)
        raise ExportError(f"The mesh failed validation ({failed}); it was not exported.")
    if result.model.params.mesh_quality is MeshQuality.PREVIEW and result.model.plan.resampled and not allow_preview:
        raise ExportError(
            "This model was generated at preview resolution. Regenerate it at final quality "
            "before exporting."
        )
    target = Path(path)
    mesh = result.model.mesh
    note = f"{mesh.dimensions()[0]:.3f}x{mesh.dimensions()[1]:.3f}x{mesh.dimensions()[2]:.3f}"
    if ascii_format:
        info = write_ascii_stl(mesh, target, ctx=ctx.subrange(0.0, 0.4))
    else:
        info = write_binary_stl(mesh, target, header_note=note, ctx=ctx.subrange(0.0, 0.4))
    verification = verify_stl_export(target, mesh, level=level, ctx=ctx.subrange(0.4, 1.0))
    report = ExportReport(
        write=info,
        verification=verification,
        mesh_sha256=result.inspection.mesh_sha256,
        timestamp_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    log.info(
        "Exported %s (%s, %d triangles, %d bytes); verification %s",
        target, info.file_format, info.triangle_count, info.file_bytes,
        "PASSED" if report.verified else "FAILED",
    )
    return report
