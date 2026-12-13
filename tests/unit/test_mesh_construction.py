"""Top-surface triangulation and solid closing."""

from __future__ import annotations

import numpy as np
import pytest
from support import random_heights, relief

from photo_to_relief.core.configuration.parameters import DiagonalMode
from photo_to_relief.core.errors import GeometryError
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.mesh_builder import grid_vertices, top_surface_faces
from photo_to_relief.geometry.normals import face_areas, face_normals
from photo_to_relief.geometry.solidify import close_solid, extra_vertex_count, perimeter_loop
from photo_to_relief.mesh.validation import validate_mesh


def grid(rows: int, cols: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 10.0 * (cols - 1), cols)
    ys = np.linspace(7.0 * (rows - 1), 0.0, rows)
    z = 5.0 + rng.random((rows, cols)) * 3.0
    return xs, ys, z


def test_grid_vertices_layout():
    xs, ys, z = grid(3, 4)
    vertices = grid_vertices(xs, ys, z)
    assert vertices.shape == (12, 3) and vertices.dtype == np.float64
    # index = row * cols + col; row 0 is the top (largest Y)
    assert tuple(vertices[0]) == (0.0, 14.0, z[0, 0])
    assert tuple(vertices[3]) == (30.0, 14.0, z[0, 3])
    assert tuple(vertices[8]) == (0.0, 0.0, z[2, 0])
    assert tuple(vertices[11]) == (30.0, 0.0, z[2, 3])


def test_grid_vertices_rejects_bad_input():
    xs, ys, z = grid(3, 4)
    with pytest.raises(GeometryError):
        grid_vertices(xs[:-1], ys, z)
    z[1, 1] = np.nan
    with pytest.raises(GeometryError):
        grid_vertices(xs, ys, z)


@pytest.mark.parametrize("diagonal", list(DiagonalMode))
def test_top_faces_count_and_upward_normals(diagonal):
    xs, ys, z = grid(17, 23, seed=3)
    vertices = grid_vertices(xs, ys, z)
    faces = top_surface_faces(z, diagonal=diagonal)
    assert faces.shape == (2 * 16 * 22, 3) and faces.dtype == np.int32
    assert faces.min() == 0 and faces.max() == 17 * 23 - 1
    normals = face_normals(vertices, faces)
    assert (normals[:, 2] > 0.0).all(), "every top triangle must face +Z"
    assert (face_areas(vertices, faces) > 0.0).all()
    # The plan projection of the triangles tiles the rectangle exactly once.
    flat = vertices.copy()
    flat[:, 2] = 0.0
    assert face_areas(flat, faces).sum() == pytest.approx(xs[-1] * ys[0])


def test_adaptive_diagonal_follows_the_flatter_direction():
    # a, b / d, e : heights chosen so that b and d are level and a, e differ.
    z = np.array([[0.0, 5.0], [5.0, 10.0]]) + 1.0
    faces = top_surface_faces(z, diagonal=DiagonalMode.ADAPTIVE)
    a, b, d, e = 0, 1, 2, 3
    assert faces.tolist() == [[a, d, b], [b, d, e]], "expected the split along b-d"
    # Now a and e are level instead.
    z = np.array([[5.0, 0.0], [10.0, 5.0]]) + 1.0
    assert top_surface_faces(z).tolist() == [[a, d, e], [a, e, b]]
    # Tie and FIXED both use a-e.
    assert top_surface_faces(np.ones((2, 2))).tolist() == [[a, d, e], [a, e, b]]
    assert top_surface_faces(z[::-1], diagonal=DiagonalMode.FIXED).tolist() == [[a, d, e], [a, e, b]]


def test_triangulation_does_not_depend_on_chunk_size():
    _, _, z = grid(41, 29, seed=9)
    reference = top_surface_faces(z, chunk_rows=1000)
    for chunk in (1, 2, 7, 40):
        assert np.array_equal(top_surface_faces(z, chunk_rows=chunk), reference)


def test_perimeter_loop_is_the_counter_clockwise_boundary():
    assert perimeter_loop(2, 2).tolist() == [2, 3, 1, 0]
    assert perimeter_loop(3, 3).tolist() == [6, 7, 8, 5, 2, 1, 0, 3]
    rows, cols = 5, 8
    loop = perimeter_loop(rows, cols)
    assert loop.size == 2 * (rows + cols) - 4 == np.unique(loop).size
    r, c = np.divmod(loop, cols)
    assert ((r == 0) | (r == rows - 1) | (c == 0) | (c == cols - 1)).all()
    # Shoelace area of the loop in plan view is positive (counter-clockwise) and full size.
    x, y = c.astype(float), (rows - 1 - r).astype(float)
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    assert area == pytest.approx((rows - 1) * (cols - 1))


@pytest.mark.parametrize(("rows", "cols"), [(2, 2), (2, 9), (9, 2), (3, 3), (16, 25)])
def test_closed_solid_is_valid_for_any_grid_size(rows, cols):
    xs, ys, z = grid(rows, cols, seed=rows * 100 + cols)
    vertices = grid_vertices(xs, ys, z, extra=extra_vertex_count(rows, cols))
    faces = top_surface_faces(z, total_vertices=vertices.shape[0])
    mesh = close_solid(vertices, faces, rows, cols)

    perimeter = 2 * (rows + cols) - 4
    assert mesh.n_vertices == rows * cols + perimeter + 1
    assert mesh.n_faces == 2 * (rows - 1) * (cols - 1) + 3 * perimeter
    report = validate_mesh(mesh)
    assert report.is_valid, report.summary_lines()
    assert report.is_watertight and report.is_manifold is True
    assert report.euler_characteristic == 2 and report.n_bodies == 1
    assert report.n_edges == 3 * mesh.n_faces // 2
    assert report.volume_mm3 > 0.0
    assert mesh.vertices[:, 2].min() == 0.0, "the back must be flat at Z = 0"


def test_side_walls_are_vertical_and_back_is_flat():
    model = relief(random_heights(20, 30), width_mm=120.0)
    mesh = model.mesh
    normals = face_normals(mesh.vertices, mesh.faces)
    top_count = 2 * 19 * 29
    ring = 2 * (20 + 30) - 4
    walls = normals[top_count : top_count + 2 * ring]
    back = normals[top_count + 2 * ring :]
    assert np.abs(walls[:, 2]).max() < 1e-12, "walls must be exactly vertical"
    assert np.allclose(back, [0.0, 0.0, -1.0], atol=1e-12)
    assert (normals[:top_count, 2] > 0.0).all()


def test_zero_thickness_is_refused():
    xs, ys, z = grid(4, 4)
    z[2, 2] = 0.0
    vertices = grid_vertices(xs, ys, z, extra=extra_vertex_count(4, 4))
    faces = top_surface_faces(z, total_vertices=vertices.shape[0])
    with pytest.raises(GeometryError, match="zero or negative thickness"):
        close_solid(vertices, faces, 4, 4)


def test_mesh_container_checks_shapes_and_hashes_content():
    with pytest.raises(ValueError):
        TriangleMesh(np.zeros((3, 2)), np.zeros((1, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        TriangleMesh(np.zeros((3, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.int32))
    with pytest.raises(ValueError):
        TriangleMesh(np.zeros((3, 3)), np.zeros((1, 3), dtype=np.uint8))
    first = relief(random_heights(6, 6), width_mm=10.0).mesh
    second = first.copy()
    assert first.content_hash() == second.content_hash()
    second.vertices[0, 2] += 1e-9
    assert first.content_hash() != second.content_hash()
