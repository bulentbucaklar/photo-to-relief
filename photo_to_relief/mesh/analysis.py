"""Mesh measurements: bounding box, volume, surface area, connected bodies."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from photo_to_relief.geometry.normals import DEFAULT_CHUNK_FACES, iter_face_chunks


def per_face_signed_volume(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray | None = None,
    chunk: int = DEFAULT_CHUNK_FACES,
) -> np.ndarray:
    """Signed volume of the tetrahedron (origin, v0, v1, v2) for every face, in mm^3.

    The sum over a closed, outward-oriented mesh is its volume. ``origin`` defaults
    to the bounding-box minimum, which keeps the terms small and the sum accurate.
    """
    if origin is None:
        origin = vertices.min(axis=0) if vertices.shape[0] else np.zeros(3)
    volumes = np.empty(faces.shape[0], dtype=np.float64)
    for part in iter_face_chunks(faces.shape[0], chunk):
        block = faces[part]
        v0 = vertices[block[:, 0]] - origin
        v1 = vertices[block[:, 1]] - origin
        v2 = vertices[block[:, 2]] - origin
        volumes[part] = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    return volumes


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Volume in mm^3: positive for a closed mesh with outward normals."""
    if faces.shape[0] == 0:
        return 0.0
    return float(per_face_signed_volume(vertices, faces).sum())


def surface_area(vertices: np.ndarray, faces: np.ndarray, chunk: int = DEFAULT_CHUNK_FACES) -> float:
    """Total triangle area in mm^2."""
    total = 0.0
    for part in iter_face_chunks(faces.shape[0], chunk):
        block = faces[part]
        v0 = vertices[block[:, 0]]
        cross = np.cross(vertices[block[:, 1]] - v0, vertices[block[:, 2]] - v0)
        total += float(0.5 * np.sqrt(np.einsum("ij,ij->i", cross, cross)).sum())
    return total


def vertex_components(n_vertices: int, edge_low: np.ndarray, edge_high: np.ndarray) -> tuple[int, np.ndarray]:
    """Connected components of the vertex graph given its undirected edges.

    Returns the component count (isolated vertices included) and a label per vertex.
    """
    # float64 weights are what csgraph works on; passing them avoids a second copy.
    graph = sparse.coo_matrix(
        (np.ones(edge_low.shape[0], dtype=np.float64), (edge_low, edge_high)),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    count, labels = csgraph.connected_components(graph, directed=False)
    return int(count), labels


def top_surface_volume(xs: np.ndarray, ys: np.ndarray, z: np.ndarray) -> float:
    """Volume between a height grid and Z = 0 by the trapezoid rule over cells.

    Independent of the triangulation: averages the four corner heights of each cell.
    For a planar cell this equals the exact volume under either diagonal split.
    Used by tests and reports as a cross-check of :func:`signed_volume`.
    """
    dx = np.diff(xs)
    dy = -np.diff(ys)
    corner_sum = z[:-1, :-1] + z[:-1, 1:] + z[1:, :-1] + z[1:, 1:]
    return float((corner_sum * 0.25 * dy[:, np.newaxis] * dx[np.newaxis, :]).sum())
