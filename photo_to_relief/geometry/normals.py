"""Face normals and areas, computed in bounded chunks."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

DEFAULT_CHUNK_FACES = 1 << 20


def iter_face_chunks(n_faces: int, chunk: int = DEFAULT_CHUNK_FACES) -> Iterator[slice]:
    for start in range(0, n_faces, chunk):
        yield slice(start, min(start + chunk, n_faces))


def face_cross_products(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """``(v1 - v0) x (v2 - v0)`` per face: direction is the normal, length twice the area."""
    v0 = vertices[faces[:, 0]]
    edge_a = vertices[faces[:, 1]] - v0
    edge_b = vertices[faces[:, 2]] - v0
    return np.cross(edge_a, edge_b)


def face_areas(vertices: np.ndarray, faces: np.ndarray, chunk: int = DEFAULT_CHUNK_FACES) -> np.ndarray:
    """Area of every face in square millimetres."""
    areas = np.empty(faces.shape[0], dtype=np.float64)
    for part in iter_face_chunks(faces.shape[0], chunk):
        cross = face_cross_products(vertices, faces[part])
        areas[part] = 0.5 * np.sqrt(np.einsum("ij,ij->i", cross, cross))
    return areas


def face_normals(vertices: np.ndarray, faces: np.ndarray, chunk: int = DEFAULT_CHUNK_FACES) -> np.ndarray:
    """Unit normal per face (``float64``). Zero-area faces get a zero vector."""
    normals = np.empty((faces.shape[0], 3), dtype=np.float64)
    for part in iter_face_chunks(faces.shape[0], chunk):
        cross = face_cross_products(vertices, faces[part])
        length = np.sqrt(np.einsum("ij,ij->i", cross, cross))
        valid = length > 0.0
        cross[valid] /= length[valid, np.newaxis]
        cross[~valid] = 0.0
        normals[part] = cross
    return normals
