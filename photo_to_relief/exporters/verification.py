"""Export verification: reopen the written STL and compare it with the model.

An export counts as verified only after the file on disk has been read back and
found to hold the same geometry. Checks:

* file size and triangle count;
* every stored coordinate equals the model coordinate rounded to float32 (so nothing
  was scaled, moved or reordered);
* bounding-box dimensions within a stated tolerance of the model's;
* enclosed volume within a stated relative tolerance;
* FULL level only: the file, welded back into a mesh, is still watertight, manifold
  and has as many distinct vertices as the model (float32 rounding merged none).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.exporters.stl_exporter import DEFAULT_CHUNK_FACES
from photo_to_relief.exporters.stl_reader import StlReadError, read_stl, weld_triangles
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.mesh.analysis import signed_volume
from photo_to_relief.mesh.validation import (
    CheckResult,
    CheckStatus,
    MeshValidationReport,
    validate_mesh,
)

#: Dimension tolerance = this many float32 steps at the largest coordinate (min 1e-6 mm).
DIMENSION_TOLERANCE_ULPS = 8
VOLUME_RELATIVE_TOLERANCE = 1e-5
NORMAL_TOLERANCE = 1e-4


class VerificationLevel(str, Enum):
    #: Size, counts, exact coordinate comparison, dimensions, volume.
    QUICK = "quick"
    #: QUICK plus welding and full mesh validation of the reopened file.
    FULL = "full"


@dataclass
class ExportVerification:
    path: Path
    file_format: str
    level: VerificationLevel
    file_bytes: int
    triangles_expected: int
    triangles_read: int
    dimensions_expected_mm: tuple[float, float, float]
    dimensions_read_mm: tuple[float, float, float]
    dimension_tolerance_mm: float
    volume_expected_mm3: float
    volume_read_mm3: float
    #: Largest difference between a model coordinate and the stored float32 value.
    max_rounding_mm: float
    checks: list[CheckResult] = field(default_factory=list)
    revalidation: MeshValidationReport | None = None

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.status is CheckStatus.PASSED for c in self.checks)

    @property
    def dimension_error_mm(self) -> float:
        return max(abs(a - b) for a, b in zip(self.dimensions_expected_mm, self.dimensions_read_mm, strict=True))

    def summary_lines(self) -> list[str]:
        read, want = self.dimensions_read_mm, self.dimensions_expected_mm
        lines = [
            f"Export verification ({self.level.value}): {'PASSED' if self.passed else 'FAILED'}",
            f"  file: {self.path} ({self.file_format}, {self.file_bytes:,} bytes, "
            f"{self.triangles_read:,} triangles)",
            f"  dimensions in file: {read[0]:.4f} x {read[1]:.4f} x {read[2]:.4f} mm",
            f"  dimensions of model: {want[0]:.4f} x {want[1]:.4f} x {want[2]:.4f} mm "
            f"(difference {self.dimension_error_mm:.2e} mm, tolerance "
            f"{self.dimension_tolerance_mm:.2e} mm)",
            f"  volume in file: {self.volume_read_mm3:,.3f} mm^3, model: "
            f"{self.volume_expected_mm3:,.3f} mm^3",
            f"  largest float32 rounding of a coordinate: {self.max_rounding_mm:.2e} mm",
            "  unit: millimetres (STL itself stores no unit)",
        ]
        for check in self.checks:
            mark = {"passed": "PASS", "failed": "FAIL", "not checked": "----"}[check.status.value]
            lines.append(f"  [{mark}] {check.name}" + (f": {check.detail}" if check.detail else ""))
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "format": self.file_format,
            "level": self.level.value,
            "passed": self.passed,
            "unit": "mm",
            "file_bytes": self.file_bytes,
            "triangles_expected": self.triangles_expected,
            "triangles_read": self.triangles_read,
            "dimensions_expected_mm": list(self.dimensions_expected_mm),
            "dimensions_read_mm": list(self.dimensions_read_mm),
            "dimension_error_mm": self.dimension_error_mm,
            "dimension_tolerance_mm": self.dimension_tolerance_mm,
            "volume_expected_mm3": self.volume_expected_mm3,
            "volume_read_mm3": self.volume_read_mm3,
            "max_rounding_mm": self.max_rounding_mm,
            "checks": [
                {"name": c.name, "status": c.status.value, "detail": c.detail} for c in self.checks
            ],
            "revalidation": None if self.revalidation is None else self.revalidation.to_dict(),
        }


def dimension_tolerance_mm(mesh: TriangleMesh) -> float:
    """Tolerance for comparing dimensions after float32 storage."""
    largest = float(np.abs(mesh.vertices).max()) if mesh.n_vertices else 0.0
    step = float(np.spacing(np.float32(largest)))
    return max(1e-6, DIMENSION_TOLERANCE_ULPS * step)


def verify_stl_export(
    path: str | os.PathLike[str],
    mesh: TriangleMesh,
    *,
    level: VerificationLevel = VerificationLevel.FULL,
    ctx: TaskContext | None = None,
) -> ExportVerification:
    """Reopen ``path`` and compare it with ``mesh``. Never modifies either."""
    ctx = ctx or null_context()
    file_path = Path(path)
    expected_dims = tuple(float(v) for v in mesh.dimensions())
    expected_volume = signed_volume(mesh.vertices, mesh.faces)
    tolerance = dimension_tolerance_mm(mesh)

    def failed(detail: str) -> ExportVerification:
        return ExportVerification(
            path=file_path, file_format="unknown", level=level,
            file_bytes=file_path.stat().st_size if file_path.exists() else 0,
            triangles_expected=mesh.n_faces, triangles_read=0,
            dimensions_expected_mm=expected_dims, dimensions_read_mm=(0.0, 0.0, 0.0),  # type: ignore[arg-type]
            dimension_tolerance_mm=tolerance, volume_expected_mm3=expected_volume,
            volume_read_mm3=0.0, max_rounding_mm=0.0,
            checks=[CheckResult("file_readable", CheckStatus.FAILED, detail)],
        )

    ctx.report(0.0, "Reopening exported file")
    try:
        data = read_stl(file_path)
    except StlReadError as exc:
        return failed(str(exc))

    checks: list[CheckResult] = [CheckResult("file_readable", CheckStatus.PASSED, data.file_format)]

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append(CheckResult(name, CheckStatus.PASSED if ok else CheckStatus.FAILED, detail))

    count_ok = data.triangle_count == mesh.n_faces
    add("triangle_count", count_ok, f"{data.triangle_count:,} read, {mesh.n_faces:,} expected")

    ctx.report(0.15, "Comparing coordinates")
    identical = count_ok
    max_rounding = 0.0
    if count_ok:
        for start in range(0, mesh.n_faces, DEFAULT_CHUNK_FACES):
            ctx.check_cancelled()
            part = slice(start, min(start + DEFAULT_CHUNK_FACES, mesh.n_faces))
            exact = mesh.vertices[mesh.faces[part]]
            stored = data.triangles[part]
            if not np.array_equal(stored, exact.astype(np.float32)):
                identical = False
            max_rounding = max(max_rounding, float(np.abs(stored.astype(np.float64) - exact).max()))
    add("coordinates_identical", identical,
        "every stored coordinate equals the model coordinate rounded to float32" if identical
        else "stored coordinates differ from the model")

    points = data.triangles.reshape(-1, 3)
    read_dims = tuple(float(v) for v in (points.max(axis=0) - points.min(axis=0)).astype(np.float64))
    dim_error = max(abs(a - b) for a, b in zip(expected_dims, read_dims, strict=True))
    add("dimensions", dim_error <= tolerance,
        f"largest difference {dim_error:.2e} mm, tolerance {tolerance:.2e} mm")

    ctx.report(0.4, "Measuring exported volume")
    origin = points.min(axis=0).astype(np.float64)
    read_volume = 0.0
    normals_ok = True
    for start in range(0, data.triangle_count, DEFAULT_CHUNK_FACES):
        ctx.check_cancelled()
        part = slice(start, min(start + DEFAULT_CHUNK_FACES, data.triangle_count))
        corners = data.triangles[part].astype(np.float64) - origin
        read_volume += float(
            np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum()
        ) / 6.0
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        length = np.sqrt(np.einsum("ij,ij->i", cross, cross))
        valid = length > 0.0
        agreement = np.einsum(
            "ij,ij->i", data.normals[part].astype(np.float64)[valid], cross[valid]
        ) / length[valid]
        if agreement.size and float(agreement.min()) < 1.0 - NORMAL_TOLERANCE:
            normals_ok = False
    relative = abs(read_volume - expected_volume) / max(abs(expected_volume), 1e-300)
    add("volume", relative <= VOLUME_RELATIVE_TOLERANCE,
        f"relative difference {relative:.2e}, tolerance {VOLUME_RELATIVE_TOLERANCE:.0e}")
    add("normals_match_winding", normals_ok,
        "stored facet normals agree with the right-hand rule" if normals_ok
        else "some stored facet normals disagree with the triangle winding")

    triangles_read = data.triangle_count
    del points
    revalidation: MeshValidationReport | None = None
    if level is VerificationLevel.FULL:
        ctx.report(0.55, "Welding and validating the exported mesh")
        welded = weld_triangles(data.triangles)
        # The triangle soup is no longer needed; release it before the validation pass.
        data.triangles = data.normals = np.zeros((0, 3), dtype=np.float32)
        add("no_vertices_merged_by_rounding", welded.n_vertices == mesh.n_vertices,
            f"{welded.n_vertices:,} distinct vertices in file, {mesh.n_vertices:,} in model")
        revalidation = validate_mesh(welded, ctx=ctx.subrange(0.6, 1.0))
        add("reopened_mesh_valid", revalidation.is_valid,
            "watertight, manifold, consistently oriented" if revalidation.is_valid
            else "; ".join(f"{c.name} ({c.detail})" for c in revalidation.failed_checks))
        add("reopened_mesh_watertight", revalidation.is_watertight)

    ctx.report(1.0, "Export verified")
    return ExportVerification(
        path=file_path, file_format=data.file_format, level=level, file_bytes=data.file_bytes,
        triangles_expected=mesh.n_faces, triangles_read=triangles_read,
        dimensions_expected_mm=expected_dims, dimensions_read_mm=read_dims,  # type: ignore[arg-type]
        dimension_tolerance_mm=tolerance, volume_expected_mm3=expected_volume,
        volume_read_mm3=read_volume, max_rounding_mm=max_rounding,
        checks=checks, revalidation=revalidation,
    )
