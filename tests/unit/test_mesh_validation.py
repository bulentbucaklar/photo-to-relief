"""Every defect class the validator must detect, plus explicit repair."""

from __future__ import annotations

import numpy as np
import pytest
from support import cube, merged, tetrahedron

from photo_to_relief.core.severity import Severity
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.mesh.analysis import signed_volume, surface_area
from photo_to_relief.mesh.repair import repair_mesh
from photo_to_relief.mesh.validation import CheckStatus, validate_mesh


def codes(report) -> set[str]:
    return {issue.code for issue in report.issues}


def test_valid_cube_passes_everything():
    mesh = cube(10.0, origin=(100.0, -50.0, 3.0))
    report = validate_mesh(mesh)
    assert report.is_valid and report.is_watertight and report.is_manifold is True
    assert report.volume_mm3 == pytest.approx(1000.0, rel=1e-12)
    assert report.surface_area_mm2 == pytest.approx(600.0, rel=1e-12)
    assert report.dimensions == pytest.approx((10.0, 10.0, 10.0))
    assert report.n_edges == 18 and report.euler_characteristic == 2 and report.n_bodies == 1
    assert report.issues == []
    # Without a structural guarantee the self-intersection check is honest about not running.
    assert report.status("self_intersections") is CheckStatus.NOT_CHECKED
    assert [c.name for c in report.unchecked] == ["self_intersections"]


def test_validation_does_not_modify_the_mesh():
    mesh = cube()
    before = mesh.content_hash()
    validate_mesh(mesh)
    assert mesh.content_hash() == before


def test_measurements():
    mesh = cube(2.0)
    assert signed_volume(mesh.vertices, mesh.faces) == pytest.approx(8.0)
    assert surface_area(mesh.vertices, mesh.faces) == pytest.approx(24.0)


def test_open_boundary_is_detected():
    mesh = cube()
    mesh.faces = np.ascontiguousarray(mesh.faces[:-1])
    report = validate_mesh(mesh)
    assert not report.is_valid and not report.is_watertight
    assert report.status("open_boundaries") is CheckStatus.FAILED
    assert "open_boundaries" in codes(report)
    assert report.volume_mm3 is None, "volume of an open mesh is meaningless"
    assert report.status("outward_orientation") is CheckStatus.NOT_CHECKED


def test_flipped_triangle_is_detected():
    mesh = cube()
    mesh.faces[3] = mesh.faces[3][::-1]
    report = validate_mesh(mesh)
    assert report.status("consistent_orientation") is CheckStatus.FAILED
    assert report.is_watertight, "a flipped triangle keeps the mesh closed"
    assert not report.is_valid


def test_inside_out_solid_is_detected():
    mesh = cube()
    mesh.faces = np.ascontiguousarray(mesh.faces[:, ::-1])
    report = validate_mesh(mesh)
    assert report.status("consistent_orientation") is CheckStatus.PASSED
    assert report.status("outward_orientation") is CheckStatus.FAILED
    assert report.volume_mm3 == pytest.approx(-1000.0)
    assert "inverted_body" in codes(report)


def test_duplicate_face_is_detected():
    mesh = cube()
    mesh.faces = np.vstack((mesh.faces, mesh.faces[:1][:, [1, 2, 0]]))  # same triangle, rotated
    report = validate_mesh(mesh)
    assert report.status("duplicate_faces") is CheckStatus.FAILED
    assert report.status("non_manifold_edges") is CheckStatus.FAILED


def test_degenerate_faces_are_detected():
    mesh = cube()
    mesh.faces = np.vstack((mesh.faces, [[0, 0, 1]])).astype(np.int32)
    report = validate_mesh(mesh)
    assert report.status("degenerate_faces") is CheckStatus.FAILED
    assert "degenerate_faces" in codes(report)

    # Zero area from collinear corners.
    vertices = np.vstack((cube().vertices, [[5.0, 0.0, 0.0]]))
    faces = np.vstack((cube().faces, [[0, 8, 1]])).astype(np.int32)
    report = validate_mesh(TriangleMesh(vertices, faces))
    assert "zero_area_faces" in codes(report)
    assert report.status("degenerate_faces") is CheckStatus.FAILED


def test_duplicate_and_unused_vertices_are_reported_as_warnings():
    mesh = cube()
    mesh.vertices = np.vstack((mesh.vertices, mesh.vertices[2], [[99.0, 99.0, 99.0]]))
    report = validate_mesh(mesh)
    found = {issue.code: issue for issue in report.issues}
    assert found["duplicate_vertices"].severity is Severity.WARNING
    assert found["unreferenced_vertices"].count == 2
    assert report.is_valid, "warnings alone do not make the mesh invalid"


def test_crack_from_unshared_vertices_is_detected():
    """Two coincident but separate vertices leave a crack that looks closed to the eye."""
    mesh = cube()
    mesh.vertices = np.vstack((mesh.vertices, mesh.vertices[6]))
    mesh.faces[2] = [4, 5, 8]  # one top triangle now uses the duplicate of vertex 6
    report = validate_mesh(mesh)
    assert report.status("open_boundaries") is CheckStatus.FAILED
    assert "duplicate_vertices" in codes(report)


def test_non_manifold_edge_is_detected():
    mesh = cube()
    mesh.vertices = np.vstack((mesh.vertices, [[5.0, 5.0, 25.0]]))
    mesh.faces = np.vstack((mesh.faces, [[4, 5, 8]])).astype(np.int32)  # fin on edge 4-5
    report = validate_mesh(mesh)
    assert report.status("non_manifold_edges") is CheckStatus.FAILED
    assert report.is_manifold is False
    assert report.status("non_manifold_vertices") is CheckStatus.NOT_CHECKED


def test_pinched_vertex_is_detected():
    """Two closed tetrahedra sharing exactly one vertex: every edge is fine, the vertex is not."""
    first = tetrahedron()
    second = tetrahedron()
    second.vertices = -second.vertices  # point reflection turns the solid inside-out ...
    second.faces = np.ascontiguousarray(second.faces[:, ::-1])  # ... so reverse the winding
    both = merged(first, second)
    both.faces[both.faces == 4] = 0  # weld the two apex vertices at the origin
    report = validate_mesh(both, expect_single_body=False)
    assert report.status("open_boundaries") is CheckStatus.PASSED
    assert report.status("non_manifold_edges") is CheckStatus.PASSED
    assert report.status("consistent_orientation") is CheckStatus.PASSED
    assert report.status("non_manifold_vertices") is CheckStatus.FAILED
    assert report.is_manifold is False and not report.is_valid
    assert "non_manifold_vertices" in codes(report)


def test_separate_bodies_are_detected():
    both = merged(cube(), cube(origin=(50.0, 0.0, 0.0)))
    strict = validate_mesh(both)
    assert strict.n_bodies == 2 and strict.status("single_body") is CheckStatus.FAILED
    relaxed = validate_mesh(both, expect_single_body=False)
    assert relaxed.is_valid and relaxed.volume_mm3 == pytest.approx(2000.0)


def test_internal_cavity_is_detected():
    """A closed shell inside the solid with inward-facing normals is unexpected geometry."""
    inner = cube(2.0, origin=(4.0, 4.0, 4.0))
    inner.faces = np.ascontiguousarray(inner.faces[:, ::-1])
    report = validate_mesh(merged(cube(), inner), expect_single_body=False)
    assert report.status("outward_orientation") is CheckStatus.FAILED
    assert "inverted_body" in codes(report)


def test_bad_indices_and_bad_coordinates_are_detected():
    mesh = cube()
    mesh.faces[0, 0] = 99
    report = validate_mesh(mesh)
    assert report.status("face_indices_in_range") is CheckStatus.FAILED and not report.is_valid

    mesh = cube()
    mesh.vertices[3, 1] = np.nan
    report = validate_mesh(mesh)
    assert report.status("finite_coordinates") is CheckStatus.FAILED and not report.is_valid
    assert report.volume_mm3 is None


def test_empty_mesh_is_invalid():
    empty = TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    assert not validate_mesh(empty).is_valid


def test_vertex_check_reports_when_skipped():
    report = validate_mesh(cube(), vertex_manifold_max_faces=5)
    assert report.status("non_manifold_vertices") is CheckStatus.NOT_CHECKED
    assert report.is_manifold is None
    assert report.is_valid and report.is_watertight


def test_structural_guarantee_is_recorded_only_for_closed_meshes():
    ok = validate_mesh(cube(), structural_guarantee="convex")
    assert ok.status("self_intersections") is CheckStatus.PASSED
    open_mesh = cube()
    open_mesh.faces = np.ascontiguousarray(open_mesh.faces[:-1])
    assert validate_mesh(open_mesh, structural_guarantee="convex").status(
        "self_intersections") is CheckStatus.NOT_CHECKED


def test_report_serialises():
    data = validate_mesh(cube()).to_dict()
    assert data["valid"] and data["watertight"] and data["manifold"] is True
    assert data["dimensions_mm"] == [10.0, 10.0, 10.0]


# ----------------------------------------------------------------------------- repair


def test_repair_reports_what_it_did_and_revalidates():
    broken = cube()
    broken.vertices = np.vstack((broken.vertices, broken.vertices[6], [[99.0, 99.0, 99.0]]))
    broken.faces[2] = [4, 5, 8]
    broken.faces = np.vstack((broken.faces, [[0, 0, 1]], broken.faces[:1])).astype(np.int32)
    original_hash = broken.content_hash()

    fixed, report = repair_mesh(broken)

    assert broken.content_hash() == original_hash, "repair must not touch the input mesh"
    assert report.before is not None and not report.before.is_valid
    assert report.modified and report.succeeded
    changed = {action.name: action.changed for action in report.actions}
    assert changed["merge coincident vertices"] == 1
    assert changed["remove degenerate triangles"] == 1
    assert changed["remove duplicate triangles"] == 1
    assert changed["remove unused vertices"] == 1
    assert validate_mesh(fixed).volume_mm3 == pytest.approx(1000.0)


def test_repair_flips_an_inside_out_body():
    inverted = cube()
    inverted.faces = np.ascontiguousarray(inverted.faces[:, ::-1])
    fixed, report = repair_mesh(inverted)
    assert report.succeeded
    assert signed_volume(fixed.vertices, fixed.faces) == pytest.approx(1000.0)


def test_repair_does_not_claim_success_on_a_hole():
    holed = cube()
    holed.faces = np.ascontiguousarray(holed.faces[:-1])
    fixed, report = repair_mesh(holed)
    assert not report.succeeded and not report.modified
    assert "STILL INVALID" in "\n".join(report.summary_lines())
    assert fixed.n_faces == 11
