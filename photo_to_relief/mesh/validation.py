"""Strict mesh validation.

Validation only inspects. It never changes the mesh; repairs live in
:mod:`photo_to_relief.mesh.repair` and must be requested explicitly.

Each check ends in exactly one state: PASSED, FAILED or NOT_CHECKED. A check that
could not run is reported as NOT_CHECKED with the reason, never as passed.

Validity here means *mesh* validity (closed, manifold, consistently oriented, no
degenerate elements). It says nothing about whether a CNC machine can cut the shape;
see :mod:`photo_to_relief.cnc.validation`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.core.severity import Severity
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.normals import face_areas
from photo_to_relief.mesh.analysis import per_face_signed_volume, vertex_components

#: A face is zero-area when its area is at most this fraction of the squared bounding-box diagonal.
ZERO_AREA_RELATIVE = 1e-14
#: Above this face count the vertex-manifold check is skipped (reported NOT_CHECKED).
VERTEX_MANIFOLD_MAX_FACES = 40_000_000
#: Edge keys pack two vertex indices and a direction bit into one int64.
_MAX_VERTICES_FOR_EDGE_KEYS = 1 << 30
_MAX_SAMPLES = 10


class CheckStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_CHECKED = "not checked"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: CheckStatus
    detail: str = ""


@dataclass(frozen=True)
class MeshIssue:
    code: str
    severity: Severity
    message: str
    count: int = 0
    #: Example element indices (faces, vertices, or vertex pairs for edges).
    samples: tuple[int, ...] = ()


@dataclass
class MeshValidationReport:
    n_vertices: int
    n_faces: int
    checks: list[CheckResult] = field(default_factory=list)
    issues: list[MeshIssue] = field(default_factory=list)
    bbox_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bbox_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume_mm3: float | None = None
    surface_area_mm2: float | None = None
    min_face_area_mm2: float | None = None
    n_edges: int | None = None
    n_bodies: int | None = None
    euler_characteristic: int | None = None
    seconds: float = 0.0

    # ------------------------------------------------------------------ queries

    def status(self, name: str) -> CheckStatus:
        for check in self.checks:
            if check.name == name:
                return check.status
        return CheckStatus.NOT_CHECKED

    @property
    def dimensions(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in zip(self.bbox_min, self.bbox_max, strict=True))  # type: ignore[return-value]

    @property
    def is_watertight(self) -> bool:
        """No open boundary edges and no edge shared by more than two faces."""
        return (
            self.status("open_boundaries") is CheckStatus.PASSED
            and self.status("non_manifold_edges") is CheckStatus.PASSED
        )

    @property
    def is_manifold(self) -> bool | None:
        """Edge- and vertex-manifold. ``None`` when the vertex check did not run."""
        if self.status("non_manifold_edges") is CheckStatus.FAILED:
            return False
        vertex = self.status("non_manifold_vertices")
        if vertex is CheckStatus.FAILED:
            return False
        if (
            self.status("non_manifold_edges") is CheckStatus.PASSED
            and vertex is CheckStatus.PASSED
        ):
            return True
        return None

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [check for check in self.checks if check.status is CheckStatus.FAILED]

    @property
    def unchecked(self) -> list[CheckResult]:
        return [check for check in self.checks if check.status is CheckStatus.NOT_CHECKED]

    @property
    def is_valid(self) -> bool:
        """True when no check failed and no ERROR issue exists.

        Checks that did not run do not count as passed: read :attr:`unchecked`.
        """
        if self.failed_checks:
            return False
        return not any(issue.severity is Severity.ERROR for issue in self.issues)

    # ------------------------------------------------------------------ output

    def summary_lines(self) -> list[str]:
        lines = [
            f"Mesh validity: {'VALID' if self.is_valid else 'INVALID'}"
            + (f" ({len(self.unchecked)} check(s) not run)" if self.unchecked else ""),
            f"Vertices {self.n_vertices:,}   triangles {self.n_faces:,}"
            + (f"   edges {self.n_edges:,}" if self.n_edges is not None else ""),
        ]
        dims = self.dimensions
        lines.append(f"Bounding box: {dims[0]:.4f} x {dims[1]:.4f} x {dims[2]:.4f} mm")
        if self.volume_mm3 is not None:
            lines.append(f"Volume: {self.volume_mm3:,.3f} mm^3 ({self.volume_mm3 / 1000.0:,.3f} cm^3)")
        if self.surface_area_mm2 is not None:
            lines.append(f"Surface area: {self.surface_area_mm2:,.3f} mm^2")
        if self.n_bodies is not None:
            lines.append(f"Bodies: {self.n_bodies}   Euler characteristic: {self.euler_characteristic}")
        for check in self.checks:
            mark = {"passed": "PASS", "failed": "FAIL", "not checked": "----"}[check.status.value]
            lines.append(f"  [{mark}] {check.name}" + (f": {check.detail}" if check.detail else ""))
        for issue in self.issues:
            lines.append(f"  {issue.severity.value.upper()}: {issue.message}")
        return lines

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.is_valid,
            "watertight": self.is_watertight,
            "manifold": self.is_manifold,
            "n_vertices": self.n_vertices,
            "n_faces": self.n_faces,
            "n_edges": self.n_edges,
            "n_bodies": self.n_bodies,
            "euler_characteristic": self.euler_characteristic,
            "bbox_min_mm": list(self.bbox_min),
            "bbox_max_mm": list(self.bbox_max),
            "dimensions_mm": list(self.dimensions),
            "volume_mm3": self.volume_mm3,
            "surface_area_mm2": self.surface_area_mm2,
            "min_face_area_mm2": self.min_face_area_mm2,
            "checks": [
                {"name": c.name, "status": c.status.value, "detail": c.detail} for c in self.checks
            ],
            "issues": [
                {
                    "code": i.code,
                    "severity": i.severity.value,
                    "message": i.message,
                    "count": i.count,
                    "samples": list(i.samples),
                }
                for i in self.issues
            ],
            "seconds": self.seconds,
        }


def _samples(indices: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in indices[:_MAX_SAMPLES])


def _next_corner(half_edges: np.ndarray) -> np.ndarray:
    """Corner at the end of each half-edge: same face, next corner (k -> (k + 1) mod 3)."""
    corner = half_edges % 3
    result = half_edges - corner
    corner += 1
    corner %= 3
    result += corner
    return result


def validate_mesh(
    mesh: TriangleMesh,
    *,
    ctx: TaskContext | None = None,
    expect_single_body: bool = True,
    structural_guarantee: str | None = None,
    vertex_manifold_max_faces: int = VERTEX_MANIFOLD_MAX_FACES,
) -> MeshValidationReport:
    """Inspect ``mesh`` and return a full report. The mesh is not modified.

    ``structural_guarantee`` is a statement, supplied by a generator that can prove
    it, of why the mesh cannot intersect itself (for example a single-valued height
    grid over a flat back). Without it the self-intersection check is reported as
    NOT_CHECKED, because no general triangle-triangle test is implemented yet.
    """
    ctx = ctx or null_context()
    started = time.perf_counter()
    vertices, faces = mesh.vertices, mesh.faces
    n, m = mesh.n_vertices, mesh.n_faces
    report = MeshValidationReport(n_vertices=n, n_faces=m)

    def add(name: str, ok: bool, detail: str = "") -> None:
        report.checks.append(CheckResult(name, CheckStatus.PASSED if ok else CheckStatus.FAILED, detail))

    def skip(name: str, reason: str) -> None:
        report.checks.append(CheckResult(name, CheckStatus.NOT_CHECKED, reason))

    def issue(code: str, severity: Severity, message: str, count: int = 0, samples: tuple[int, ...] = ()) -> None:
        report.issues.append(MeshIssue(code, severity, message, count, samples))

    # ---------------------------------------------------------------- basics
    ctx.report(0.0, "Validating: basic checks")
    if m == 0 or n == 0:
        add("non_empty", False, "the mesh has no triangles")
        issue("empty_mesh", Severity.ERROR, "The mesh is empty.")
        report.seconds = time.perf_counter() - started
        return report
    add("non_empty", True)

    finite_rows = np.isfinite(vertices).all(axis=1)
    finite = bool(finite_rows.all())
    add("finite_coordinates", finite)
    if not finite:
        bad = np.flatnonzero(~finite_rows)
        issue("non_finite_vertices", Severity.ERROR,
              f"{bad.size} vertices have NaN or infinite coordinates.", int(bad.size), _samples(bad))

    in_range = bool(faces.min() >= 0 and faces.max() < n)
    add("face_indices_in_range", in_range)
    if not in_range:
        bad = np.flatnonzero(((faces < 0) | (faces >= n)).any(axis=1))
        issue("face_index_out_of_range", Severity.ERROR,
              f"{bad.size} triangles reference vertices that do not exist.", int(bad.size), _samples(bad))
        for name in ("degenerate_faces", "duplicate_faces", "open_boundaries", "non_manifold_edges",
                     "consistent_orientation", "non_manifold_vertices", "single_body",
                     "outward_orientation", "self_intersections"):
            skip(name, "face indices are out of range")
        report.seconds = time.perf_counter() - started
        return report

    if finite:
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        report.bbox_min = (float(low[0]), float(low[1]), float(low[2]))
        report.bbox_max = (float(high[0]), float(high[1]), float(high[2]))
        diagonal_sq = float(((high - low) ** 2).sum())
    else:
        diagonal_sq = 0.0

    # ---------------------------------------------------------------- degenerate faces
    ctx.report(0.05, "Validating: degenerate triangles")
    index_degenerate = (
        (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    )
    n_index_degenerate = int(index_degenerate.sum())
    n_zero_area = 0
    if finite:
        areas = face_areas(vertices, faces)
        zero_area = (areas <= ZERO_AREA_RELATIVE * diagonal_sq) & ~index_degenerate
        n_zero_area = int(zero_area.sum())
        report.surface_area_mm2 = float(areas.sum())
        report.min_face_area_mm2 = float(areas.min())
        if n_zero_area:
            issue("zero_area_faces", Severity.ERROR,
                  f"{n_zero_area} triangles have zero area (collinear or coincident corners).",
                  n_zero_area, _samples(np.flatnonzero(zero_area)))
        del areas
    if n_index_degenerate:
        issue("degenerate_faces", Severity.ERROR,
              f"{n_index_degenerate} triangles use the same vertex more than once.",
              n_index_degenerate, _samples(np.flatnonzero(index_degenerate)))
    if finite:
        add("degenerate_faces", n_index_degenerate == 0 and n_zero_area == 0,
            "" if n_index_degenerate + n_zero_area == 0
            else f"{n_index_degenerate} repeated-vertex, {n_zero_area} zero-area")
    elif n_index_degenerate:
        add("degenerate_faces", False, f"{n_index_degenerate} repeated-vertex")
    else:
        skip("degenerate_faces", "zero-area test needs finite coordinates")

    # ---------------------------------------------------------------- duplicates
    ctx.report(0.15, "Validating: duplicate triangles and vertices")
    sorted_faces = np.sort(faces, axis=1)
    order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
    ordered = sorted_faces[order]
    same_as_previous = (ordered[1:] == ordered[:-1]).all(axis=1)
    n_duplicate_faces = int(same_as_previous.sum())
    add("duplicate_faces", n_duplicate_faces == 0,
        "" if n_duplicate_faces == 0 else f"{n_duplicate_faces} duplicates")
    if n_duplicate_faces:
        issue("duplicate_faces", Severity.ERROR,
              f"{n_duplicate_faces} triangles duplicate another triangle.",
              n_duplicate_faces, _samples(order[1:][same_as_previous]))
    del sorted_faces, order, ordered, same_as_previous
    ctx.check_cancelled()

    if finite:
        order = np.lexsort((vertices[:, 2], vertices[:, 1], vertices[:, 0]))
        ordered_vertices = vertices[order]
        coincident = (ordered_vertices[1:] == ordered_vertices[:-1]).all(axis=1)
        n_duplicate_vertices = int(coincident.sum())
        if n_duplicate_vertices:
            issue("duplicate_vertices", Severity.WARNING,
                  f"{n_duplicate_vertices} vertices coincide exactly with another vertex.",
                  n_duplicate_vertices, _samples(order[1:][coincident]))
        del order, ordered_vertices, coincident

    referenced = np.zeros(n, dtype=bool)
    referenced[faces.ravel()] = True
    n_unreferenced = int(n - referenced.sum())
    if n_unreferenced:
        issue("unreferenced_vertices", Severity.WARNING,
              f"{n_unreferenced} vertices are not used by any triangle.",
              n_unreferenced, _samples(np.flatnonzero(~referenced)))

    # ---------------------------------------------------------------- edges
    ctx.report(0.3, "Validating: edges")
    if n >= _MAX_VERTICES_FOR_EDGE_KEYS:
        for name in ("open_boundaries", "non_manifold_edges", "consistent_orientation",
                     "non_manifold_vertices", "single_body", "outward_orientation"):
            skip(name, f"more than {_MAX_VERTICES_FOR_EDGE_KEYS:,} vertices")
        skip("self_intersections", "topology was not analysed")
        report.seconds = time.perf_counter() - started
        return report

    usable = faces if n_index_degenerate == 0 else faces[~index_degenerate]
    usable_count = usable.shape[0]
    if usable_count == 0:
        for name in ("open_boundaries", "non_manifold_edges", "consistent_orientation",
                     "non_manifold_vertices", "single_body", "outward_orientation",
                     "self_intersections"):
            skip(name, "no usable triangles")
        report.seconds = time.perf_counter() - started
        return report

    # Half-edge h = 3 * face + corner runs from usable[face, corner] to the next corner.
    key = np.empty(3 * usable_count, dtype=np.int64)
    for corner in range(3):
        start = usable[:, corner].astype(np.int64)
        end = usable[:, (corner + 1) % 3].astype(np.int64)
        packed = np.minimum(start, end) * n + np.maximum(start, end)
        packed *= 2
        packed += start > end
        key[corner::3] = packed
    del start, end, packed
    ctx.check_cancelled()

    # Positions and half-edge ids fit in int32 for any mesh below 715 million triangles;
    # using it halves the memory of everything derived from the sorted keys.
    compact = np.int32 if 3 * usable_count < np.iinfo(np.int32).max else np.int64
    check_vertices = usable_count <= vertex_manifold_max_faces
    permutation: np.ndarray | None = None
    if check_vertices:
        order = np.argsort(key, kind="stable")
        key = key[order]
        permutation = order.astype(compact, copy=False)
        del order
    else:
        key.sort()
    ctx.report(0.55, "Validating: edge manifoldness")

    is_start = np.empty(key.shape[0], dtype=bool)
    is_start[0] = True
    np.not_equal(key[1:] >> 1, key[:-1] >> 1, out=is_start[1:])
    starts = np.flatnonzero(is_start).astype(compact, copy=False)
    del is_start
    counts = np.diff(starts, append=np.array([key.shape[0]], dtype=compact))
    report.n_edges = int(starts.shape[0])

    undirected = key[starts] >> 1
    edge_low = (undirected // n).astype(np.int32)
    edge_high = (undirected % n).astype(np.int32)
    del undirected

    open_edges = counts == 1
    n_open = int(open_edges.sum())
    add("open_boundaries", n_open == 0, "" if n_open == 0 else f"{n_open} boundary edges")
    if n_open:
        picks = np.flatnonzero(open_edges)[: _MAX_SAMPLES // 2]
        pairs = np.stack((edge_low[picks], edge_high[picks]), axis=1).ravel()
        issue("open_boundaries", Severity.ERROR,
              f"{n_open} edges belong to only one triangle: the mesh is not closed. "
              "Samples are vertex pairs.", n_open, _samples(pairs))

    over_shared = counts > 2
    n_over_shared = int(over_shared.sum())
    add("non_manifold_edges", n_over_shared == 0,
        "" if n_over_shared == 0 else f"{n_over_shared} edges shared by more than two triangles")
    if n_over_shared:
        picks = np.flatnonzero(over_shared)[: _MAX_SAMPLES // 2]
        pairs = np.stack((edge_low[picks], edge_high[picks]), axis=1).ravel()
        issue("non_manifold_edges", Severity.ERROR,
              f"{n_over_shared} edges are shared by more than two triangles. "
              "Samples are vertex pairs.", n_over_shared, _samples(pairs))

    paired = counts == 2
    pair_starts = starts[paired]
    same_direction = (key[pair_starts] & 1) == (key[pair_starts + 1] & 1)
    n_inconsistent = int(same_direction.sum())
    add("consistent_orientation", n_inconsistent == 0,
        "" if n_inconsistent == 0 else f"{n_inconsistent} edges with equal winding on both sides")
    if n_inconsistent:
        picks = np.flatnonzero(paired)[same_direction][: _MAX_SAMPLES // 2]
        pairs = np.stack((edge_low[picks], edge_high[picks]), axis=1).ravel()
        issue("inconsistent_orientation", Severity.ERROR,
              f"{n_inconsistent} edges are traversed in the same direction by both adjacent "
              "triangles: neighbouring normals disagree. Samples are vertex pairs.",
              n_inconsistent, _samples(pairs))
    del key, starts, counts, open_edges, over_shared, paired, same_direction
    ctx.check_cancelled()

    # ---------------------------------------------------------------- vertex manifoldness
    # Corner c = 3 * face + k is the use of vertex usable[face, k] by that face. Two corners
    # at the same vertex are linked when their faces share an edge there. A vertex is
    # manifold when all its corners form one linked fan.
    ctx.report(0.65, "Validating: vertex manifoldness")
    if not check_vertices:
        skip("non_manifold_vertices",
             f"skipped above {vertex_manifold_max_faces:,} triangles (memory)")
    elif n_over_shared:
        skip("non_manifold_vertices", "requires edge-manifold topology")
    else:
        assert permutation is not None
        corner_vertex = usable.reshape(-1)
        n_pairs = pair_starts.shape[0]
        half_a = permutation[pair_starts]
        pair_starts += 1
        half_b = permutation[pair_starts]
        del permutation, pair_starts
        same = corner_vertex[half_a] == corner_vertex[half_b]
        link_from = np.empty(2 * n_pairs, dtype=compact)
        link_to = np.empty(2 * n_pairs, dtype=compact)
        link_from[:n_pairs] = half_a
        link_from[n_pairs:] = _next_corner(half_a)
        del half_a
        end_b = _next_corner(half_b)
        link_to[:n_pairs] = np.where(same, half_b, end_b)
        link_to[n_pairs:] = np.where(same, end_b, half_b)
        del half_b, end_b, same
        graph = sparse.coo_matrix(
            (np.ones(link_from.shape[0], dtype=np.float64), (link_from, link_to)),
            shape=(3 * usable_count, 3 * usable_count),
        ).tocsr()
        del link_from, link_to
        n_fans, fan_label = csgraph.connected_components(graph, directed=False)
        del graph
        fan_vertex = np.empty(n_fans, dtype=corner_vertex.dtype)
        fan_vertex[fan_label] = corner_vertex
        del fan_label
        fans_per_vertex = np.bincount(fan_vertex, minlength=n)
        del fan_vertex
        pinched = np.flatnonzero(fans_per_vertex > 1)
        add("non_manifold_vertices", pinched.size == 0,
            "" if pinched.size == 0 else f"{pinched.size} vertices join separate triangle fans")
        if pinched.size:
            issue("non_manifold_vertices", Severity.ERROR,
                  f"{pinched.size} vertices connect triangle fans that touch only at that point.",
                  int(pinched.size), _samples(pinched))
        del fans_per_vertex
    permutation = None

    # ---------------------------------------------------------------- bodies and orientation
    ctx.report(0.85, "Validating: bodies, volume, orientation")
    _, labels = vertex_components(n, edge_low, edge_high)
    del edge_low, edge_high
    used_labels = np.unique(labels[referenced])
    report.n_bodies = int(used_labels.shape[0])
    n_referenced = int(referenced.sum())
    report.euler_characteristic = n_referenced - report.n_edges + usable_count
    if expect_single_body:
        add("single_body", report.n_bodies == 1,
            "" if report.n_bodies == 1 else f"{report.n_bodies} separate bodies")
        if report.n_bodies != 1:
            issue("multiple_bodies", Severity.ERROR,
                  f"The mesh consists of {report.n_bodies} disconnected bodies; one was expected.",
                  report.n_bodies)
    elif report.n_bodies != 1:
        issue("multiple_bodies", Severity.INFO,
              f"The mesh consists of {report.n_bodies} disconnected bodies.", report.n_bodies)

    closed_and_consistent = n_open == 0 and n_over_shared == 0 and n_inconsistent == 0
    if finite:
        face_volume = per_face_signed_volume(vertices, usable)
        if closed_and_consistent:
            report.volume_mm3 = float(face_volume.sum())
            body_volume = np.bincount(labels[usable[:, 0]], weights=face_volume,
                                      minlength=int(labels.max()) + 1)[used_labels]
            inverted = int((body_volume <= 0.0).sum())
            add("outward_orientation", inverted == 0,
                "" if inverted == 0 else f"{inverted} bodies with non-positive volume")
            if inverted:
                issue("inverted_body", Severity.ERROR,
                      f"{inverted} closed bodies have non-positive volume: normals point inward "
                      "or the body is an internal cavity.", inverted)
        else:
            skip("outward_orientation", "requires a closed, consistently oriented mesh")
    else:
        skip("outward_orientation", "requires finite coordinates")

    # ---------------------------------------------------------------- self-intersection
    if structural_guarantee and closed_and_consistent and finite:
        report.checks.append(CheckResult(
            "self_intersections", CheckStatus.PASSED, f"by construction: {structural_guarantee}"))
    else:
        skip("self_intersections", "general triangle-triangle intersection test is not implemented")

    report.seconds = time.perf_counter() - started
    ctx.report(1.0, "Validation finished")
    return report
