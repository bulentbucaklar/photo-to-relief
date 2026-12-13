"""Explicit, reported mesh repairs.

Nothing in the generation or export path calls these functions on its own. A repair
is a change to the model and is always requested by the user. Each action is listed
in the :class:`RepairReport` with what it found and what it changed, and the result
is validated again: a repair that ran is not the same as a mesh that is valid.

Only repairs that cannot change the shape are implemented: removing elements that
enclose no volume, merging vertices that coincide exactly, and flipping a body that
is entirely inside-out. Hole filling and intersection removal alter the surface and
are deliberately absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.mesh_builder import index_dtype
from photo_to_relief.geometry.normals import face_areas
from photo_to_relief.mesh.analysis import signed_volume
from photo_to_relief.mesh.validation import (
    ZERO_AREA_RELATIVE,
    CheckStatus,
    MeshValidationReport,
    validate_mesh,
)


@dataclass(frozen=True)
class RepairAction:
    name: str
    attempted: bool
    changed: int
    detail: str


@dataclass
class RepairReport:
    actions: list[RepairAction] = field(default_factory=list)
    before: MeshValidationReport | None = None
    after: MeshValidationReport | None = None

    @property
    def modified(self) -> bool:
        return any(action.changed for action in self.actions)

    @property
    def succeeded(self) -> bool:
        """True only when the mesh validates after the repair."""
        return self.after is not None and self.after.is_valid

    def summary_lines(self) -> list[str]:
        lines = ["Mesh repair (explicitly requested):"]
        for action in self.actions:
            state = "not needed" if not action.attempted else f"changed {action.changed}"
            lines.append(f"  {action.name}: {state}. {action.detail}".rstrip())
        if self.after is not None:
            verdict = "VALID" if self.after.is_valid else "STILL INVALID"
            lines.append(f"Result after repair: {verdict}")
        return lines


def merge_duplicate_vertices(mesh: TriangleMesh) -> tuple[TriangleMesh, int]:
    """Merge vertices with exactly equal coordinates. Returns the mesh and the merge count."""
    unique, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    merged = mesh.n_vertices - unique.shape[0]
    if merged == 0:
        return mesh, 0
    faces = inverse.reshape(-1)[mesh.faces].astype(index_dtype(unique.shape[0]))
    return TriangleMesh(np.ascontiguousarray(unique, dtype=np.float64), faces), merged


def remove_degenerate_faces(mesh: TriangleMesh) -> tuple[TriangleMesh, int]:
    """Drop triangles with a repeated vertex or zero area."""
    faces = mesh.faces
    repeated = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    diagonal_sq = float((mesh.dimensions() ** 2).sum())
    flat = face_areas(mesh.vertices, faces) <= ZERO_AREA_RELATIVE * diagonal_sq
    drop = repeated | flat
    removed = int(drop.sum())
    if removed == 0:
        return mesh, 0
    return TriangleMesh(mesh.vertices, np.ascontiguousarray(faces[~drop])), removed


def remove_duplicate_faces(mesh: TriangleMesh) -> tuple[TriangleMesh, int]:
    """Keep the first of every set of triangles that use the same three vertices."""
    canonical = np.sort(mesh.faces, axis=1)
    _, first = np.unique(canonical, axis=0, return_index=True)
    removed = mesh.n_faces - first.shape[0]
    if removed == 0:
        return mesh, 0
    return TriangleMesh(mesh.vertices, np.ascontiguousarray(mesh.faces[np.sort(first)])), removed


def remove_unreferenced_vertices(mesh: TriangleMesh) -> tuple[TriangleMesh, int]:
    used = np.zeros(mesh.n_vertices, dtype=bool)
    used[mesh.faces.ravel()] = True
    removed = int(mesh.n_vertices - used.sum())
    if removed == 0:
        return mesh, 0
    remap = np.cumsum(used) - 1
    faces = remap[mesh.faces].astype(index_dtype(int(used.sum())))
    return TriangleMesh(np.ascontiguousarray(mesh.vertices[used]), faces), removed


def flip_orientation(mesh: TriangleMesh) -> TriangleMesh:
    """Reverse the winding of every triangle."""
    return TriangleMesh(mesh.vertices, np.ascontiguousarray(mesh.faces[:, ::-1]))


def repair_mesh(mesh: TriangleMesh) -> tuple[TriangleMesh, RepairReport]:
    """Apply the shape-preserving repairs and validate before and after.

    The input mesh is left untouched; a new mesh is returned. Read
    :attr:`RepairReport.succeeded` before trusting the result.
    """
    report = RepairReport(before=validate_mesh(mesh))
    current = mesh

    current, changed = merge_duplicate_vertices(current)
    report.actions.append(RepairAction(
        "merge coincident vertices", True, changed, "Exact coordinate matches only."))

    current, changed = remove_degenerate_faces(current)
    report.actions.append(RepairAction(
        "remove degenerate triangles", True, changed, "Repeated-vertex and zero-area triangles."))

    current, changed = remove_duplicate_faces(current)
    report.actions.append(RepairAction("remove duplicate triangles", True, changed, ""))

    current, changed = remove_unreferenced_vertices(current)
    report.actions.append(RepairAction("remove unused vertices", True, changed, ""))

    interim = validate_mesh(current)
    closed = (
        interim.status("open_boundaries") is CheckStatus.PASSED
        and interim.status("non_manifold_edges") is CheckStatus.PASSED
        and interim.status("consistent_orientation") is CheckStatus.PASSED
    )
    if closed and interim.n_bodies == 1 and signed_volume(current.vertices, current.faces) < 0.0:
        current = flip_orientation(current)
        report.actions.append(RepairAction(
            "flip inward-facing body", True, current.n_faces, "All normals pointed inward."))
        report.after = validate_mesh(current)
    else:
        report.actions.append(RepairAction("flip inward-facing body", False, 0, ""))
        report.after = interim
    return current, report
