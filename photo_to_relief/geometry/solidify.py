"""Closing a height-grid surface into a watertight solid.

The solid has three parts that share vertices exactly:

* the top surface (the height grid);
* side walls: one vertical quad strip from every top boundary edge straight down to
  a matching vertex on the back plane;
* the flat back: a triangle fan from one centre vertex to the back boundary ring.

Walls go straight down, vertex for vertex, because any wall that fans out to fewer
back vertices can fold over itself where the boundary profile dips. The back uses a
centre fan because the ring has many collinear vertices: a fan from an interior
point never produces a zero-area triangle and adds only ``perimeter`` triangles,
where a full back grid would double the triangle count for a face that is planar.
"""

from __future__ import annotations

import numpy as np

from photo_to_relief.core.errors import GeometryError
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.mesh_builder import index_dtype


def perimeter_count(n_rows: int, n_cols: int) -> int:
    return 2 * (n_rows + n_cols) - 4


def perimeter_loop(n_rows: int, n_cols: int) -> np.ndarray:
    """Indices of the boundary vertices of the top grid, counter-clockwise seen from +Z.

    Starts at the lower-left corner (last row, first column): along the bottom edge
    in +X, up the right edge, back along the top edge, down the left edge.
    """
    if n_rows < 2 or n_cols < 2:
        raise GeometryError("The height grid needs at least 2 x 2 samples.")
    last_row = (n_rows - 1) * n_cols
    bottom = last_row + np.arange(n_cols, dtype=np.int64)
    right = np.arange(n_rows - 2, -1, -1, dtype=np.int64) * n_cols + (n_cols - 1)
    top = np.arange(n_cols - 2, -1, -1, dtype=np.int64)
    left = np.arange(1, n_rows - 1, dtype=np.int64) * n_cols
    return np.concatenate((bottom, right, top, left))


def extra_vertex_count(n_rows: int, n_cols: int) -> int:
    """Vertices the solid adds to the top grid: the back ring plus the back centre."""
    return perimeter_count(n_rows, n_cols) + 1


def close_solid(
    vertices: np.ndarray,
    top_faces: np.ndarray,
    n_rows: int,
    n_cols: int,
    *,
    back_z: float = 0.0,
) -> TriangleMesh:
    """Add side walls and a flat back to a top surface.

    ``vertices`` must hold the ``n_rows * n_cols`` top vertices followed by
    :func:`extra_vertex_count` free rows, which this function fills. Every top
    vertex must lie strictly above ``back_z``; otherwise the solid would have zero
    thickness somewhere and could not be watertight and manifold.
    """
    n_top = n_rows * n_cols
    ring = perimeter_count(n_rows, n_cols)
    if vertices.shape != (n_top + ring + 1, 3):
        raise GeometryError("Vertex array does not have room for the solid's back vertices.")
    lowest = float(vertices[:n_top, 2].min())
    if not lowest > back_z:
        raise GeometryError(
            f"The surface reaches Z = {lowest:g} mm, not above the back plane at "
            f"{back_z:g} mm: the solid would have zero or negative thickness."
        )

    loop = perimeter_loop(n_rows, n_cols)
    back_ring = n_top + np.arange(ring, dtype=np.int64)
    centre = n_top + ring
    vertices[n_top:centre, 0:2] = vertices[loop, 0:2]
    vertices[n_top:centre, 2] = back_z
    x_low, x_high = vertices[0, 0], vertices[n_cols - 1, 0]
    y_high, y_low = vertices[0, 1], vertices[n_top - 1, 1]
    vertices[centre] = (0.5 * (x_low + x_high), 0.5 * (y_low + y_high), back_z)

    loop_next = np.roll(loop, -1)
    back_next = np.roll(back_ring, -1)
    dtype = index_dtype(vertices.shape[0])
    faces = np.empty((top_faces.shape[0] + 3 * ring, 3), dtype=dtype)
    faces[: top_faces.shape[0]] = top_faces
    cursor = top_faces.shape[0]

    # Walls. Travelling counter-clockwise (seen from +Z) the outside is on the right,
    # so (back_k, back_k+1, top_k+1) and (back_k, top_k+1, top_k) face outward.
    walls = faces[cursor : cursor + 2 * ring].reshape(ring, 2, 3)
    walls[:, 0, 0] = back_ring
    walls[:, 0, 1] = back_next
    walls[:, 0, 2] = loop_next
    walls[:, 1, 0] = back_ring
    walls[:, 1, 1] = loop_next
    walls[:, 1, 2] = loop
    cursor += 2 * ring

    # Back fan, facing -Z.
    back = faces[cursor : cursor + ring]
    back[:, 0] = centre
    back[:, 1] = back_next
    back[:, 2] = back_ring

    return TriangleMesh(vertices=vertices, faces=faces)
