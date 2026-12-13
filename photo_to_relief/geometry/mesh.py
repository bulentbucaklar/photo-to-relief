"""Indexed triangle mesh container."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from photo_to_relief import LENGTH_UNIT


@dataclass(eq=False)
class TriangleMesh:
    """Vertices in millimetres (``float64``) and triangles as vertex indices.

    Triangles are wound counter-clockwise when seen from outside the solid.
    """

    #: Shape ``(n, 3)``, ``float64``.
    vertices: np.ndarray
    #: Shape ``(m, 3)``, ``int32`` or ``int64``.
    faces: np.ndarray
    units: str = LENGTH_UNIT

    def __post_init__(self) -> None:
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must have shape (n, 3).")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces must have shape (m, 3).")
        if self.vertices.dtype != np.float64:
            raise ValueError("vertices must be float64.")
        if self.faces.dtype not in (np.int32, np.int64):
            raise ValueError("faces must be int32 or int64.")

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Minimum and maximum corner of the axis-aligned bounding box."""
        if self.n_vertices == 0:
            zero = np.zeros(3)
            return zero, zero.copy()
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def dimensions(self) -> np.ndarray:
        """Bounding-box size along X, Y, Z in millimetres."""
        low, high = self.bounds()
        return high - low

    def content_hash(self) -> str:
        """SHA-256 over the exact vertex and face values. Equal hash means identical geometry.

        Indices are hashed as int64 so the result does not depend on the index type.
        Data is fed in blocks; no second copy of the mesh is made.
        """
        digest = hashlib.sha256()
        digest.update(str(self.vertices.shape).encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(self.vertices)).cast("B"))
        digest.update(str(self.faces.shape).encode("ascii"))
        block = 1 << 20
        for start in range(0, self.n_faces, block):
            digest.update(self.faces[start : start + block].astype(np.int64).tobytes())
        return digest.hexdigest()

    def copy(self) -> TriangleMesh:
        return TriangleMesh(self.vertices.copy(), self.faces.copy(), self.units)
