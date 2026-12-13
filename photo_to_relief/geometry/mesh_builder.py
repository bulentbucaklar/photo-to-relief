"""Triangulation of the top surface of a height grid.

Vertex ``(row, col)`` has index ``row * n_cols + col``. Each grid cell becomes two
triangles wound counter-clockwise when seen from +Z (row 0 is the largest Y), so
every top normal has a positive Z component.

Cell corners::

    a = (r, c)      b = (r, c+1)        a --- b      +Y
    d = (r+1, c)    e = (r+1, c+1)      |     |       ^
                                        d --- e       +--> +X

Diagonal a-e gives triangles (a, d, e), (a, e, b); diagonal b-d gives (a, d, b),
(b, d, e).
"""

from __future__ import annotations

import numpy as np

from photo_to_relief.core.configuration.parameters import DiagonalMode
from photo_to_relief.core.errors import GeometryError
from photo_to_relief.core.progress import TaskContext, null_context

#: Grid rows triangulated per step; bounds temporary memory and cancellation latency.
DEFAULT_CHUNK_ROWS = 256


def index_dtype(vertex_count: int) -> type[np.signedinteger]:
    """Smallest signed index type that can address ``vertex_count`` vertices."""
    return np.int32 if vertex_count <= np.iinfo(np.int32).max else np.int64


def grid_vertices(xs: np.ndarray, ys: np.ndarray, z: np.ndarray, extra: int = 0) -> np.ndarray:
    """Vertex array for the grid, with ``extra`` uninitialised rows appended.

    Allocated once so the solid's back vertices can be written without a second copy
    of the top surface.
    """
    n_rows, n_cols = z.shape
    if xs.shape != (n_cols,) or ys.shape != (n_rows,):
        raise GeometryError("Grid coordinates do not match the height grid shape.")
    if not bool(np.isfinite(z).all()):
        raise GeometryError("Height grid contains NaN or infinite values.")
    count = n_rows * n_cols
    vertices = np.empty((count + extra, 3), dtype=np.float64)
    top = vertices[:count].reshape(n_rows, n_cols, 3)
    top[:, :, 0] = xs[np.newaxis, :]
    top[:, :, 1] = ys[:, np.newaxis]
    top[:, :, 2] = z
    return vertices


def top_surface_faces(
    z: np.ndarray,
    *,
    diagonal: DiagonalMode = DiagonalMode.ADAPTIVE,
    total_vertices: int | None = None,
    ctx: TaskContext | None = None,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> np.ndarray:
    """Return the ``(2 (rows-1) (cols-1), 3)`` triangles of the top surface.

    With :attr:`DiagonalMode.ADAPTIVE` each cell is split along the diagonal whose end
    points differ less in height, which follows ridges and edges instead of cutting
    across them. Ties use diagonal a-e. The choice depends only on the heights, so
    it is deterministic.
    """
    ctx = ctx or null_context()
    n_rows, n_cols = z.shape
    if n_rows < 2 or n_cols < 2:
        raise GeometryError("The height grid needs at least 2 x 2 samples.")
    dtype = index_dtype(total_vertices if total_vertices is not None else n_rows * n_cols)
    cells_per_row = n_cols - 1
    faces = np.empty((2 * (n_rows - 1) * cells_per_row, 3), dtype=dtype)
    column = np.arange(cells_per_row, dtype=np.int64)

    for start in range(0, n_rows - 1, chunk_rows):
        stop = min(start + chunk_rows, n_rows - 1)
        ctx.report(start / (n_rows - 1), "Triangulating surface")
        rows = np.arange(start, stop, dtype=np.int64)[:, np.newaxis]
        a = rows * n_cols + column[np.newaxis, :]
        b = a + 1
        d = a + n_cols
        e = d + 1
        if diagonal is DiagonalMode.ADAPTIVE:
            block = z[start : stop + 1]
            along_ae = np.abs(block[:-1, :-1] - block[1:, 1:]) <= np.abs(
                block[:-1, 1:] - block[1:, :-1]
            )
        else:
            along_ae = np.ones(a.shape, dtype=bool)

        out = faces[2 * start * cells_per_row : 2 * stop * cells_per_row].reshape(
            stop - start, cells_per_row, 2, 3
        )
        out[:, :, 0, 0] = a
        out[:, :, 0, 1] = d
        out[:, :, 0, 2] = np.where(along_ae, e, b)
        out[:, :, 1, 0] = np.where(along_ae, a, b)
        out[:, :, 1, 1] = np.where(along_ae, e, d)
        out[:, :, 1, 2] = np.where(along_ae, b, e)
    ctx.report(1.0, "Triangulating surface")
    return faces
