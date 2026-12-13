"""Shared builders for tests: reference meshes, synthetic height maps, file helpers."""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

from photo_to_relief.core.configuration.parameters import GeometryMode, ReliefParameters
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.relief_builder import ReliefModel, build_relief
from photo_to_relief.heightmap.heightfield import HeightField, heightfield_from_array

_CUBE_VERTICES = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)
# Outward-facing, counter-clockwise seen from outside.
_CUBE_FACES = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # bottom (-Z)
        [4, 5, 6], [4, 6, 7],  # top (+Z)
        [0, 1, 5], [0, 5, 4],  # front (-Y)
        [2, 3, 7], [2, 7, 6],  # back (+Y)
        [0, 4, 7], [0, 7, 3],  # left (-X)
        [1, 2, 6], [1, 6, 5],  # right (+X)
    ],
    dtype=np.int32,
)


def cube(size: float = 10.0, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> TriangleMesh:
    """Closed cube with outward normals. Volume ``size ** 3``."""
    return TriangleMesh(_CUBE_VERTICES * size + np.asarray(origin, dtype=np.float64), _CUBE_FACES.copy())


def tetrahedron(apex: tuple[float, float, float] = (0.0, 0.0, 0.0), size: float = 1.0) -> TriangleMesh:
    """Closed tetrahedron with one corner at ``apex`` and outward normals."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64) * size
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    return TriangleMesh(vertices + np.asarray(apex, dtype=np.float64), faces)


def merged(first: TriangleMesh, second: TriangleMesh) -> TriangleMesh:
    """Two meshes in one, vertices kept separate."""
    vertices = np.vstack((first.vertices, second.vertices))
    faces = np.vstack((first.faces, second.faces + first.n_vertices)).astype(np.int32)
    return TriangleMesh(vertices, faces)


def field(array: np.ndarray) -> HeightField:
    return heightfield_from_array(np.asarray(array), description="test")


def relief(array: np.ndarray, **parameters: object) -> ReliefModel:
    """Build a relief. Positive mode (base 5 mm, relief 10 mm) unless a mode is given."""
    parameters.setdefault("mode", GeometryMode.POSITIVE)
    return build_relief(field(array), ReliefParameters(**parameters))  # type: ignore[arg-type]


def random_heights(rows: int, cols: int, seed: int = 7) -> np.ndarray:
    """Reproducible rough 16-bit height map."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 65536, size=(rows, cols), dtype=np.uint16)


def write_image(path: Path, array: np.ndarray) -> Path:
    """Write with OpenCV through a byte buffer so non-ASCII paths work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, array)
    assert ok, f"cannot encode {path.suffix}"
    encoded.tofile(path)
    return path


def png_header(path: Path) -> tuple[int, int, int, int]:
    """Width, height, bit depth and colour type read straight from the PNG IHDR chunk."""
    with open(path, "rb") as handle:
        data = handle.read(33)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    width, height, bit_depth, colour_type = struct.unpack(">IIBB", data[16:26])
    return width, height, bit_depth, colour_type
