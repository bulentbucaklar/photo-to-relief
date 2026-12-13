"""STL reader used to verify exports by reopening them.

Reads binary and ASCII STL into a triangle soup and can weld it back into an indexed
mesh by exact coordinate match. The reader only parses numbers; no content of an
imported file is ever executed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photo_to_relief.core.errors import InvalidInputError
from photo_to_relief.exporters.stl_exporter import STL_HEADER_BYTES, STL_RECORD
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.geometry.mesh_builder import index_dtype

_ASCII_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")
_ASCII_NORMAL = re.compile(rb"facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)")


class StlReadError(InvalidInputError):
    """The file is not a readable STL."""


@dataclass(eq=False)
class StlData:
    #: Corner coordinates as stored, shape ``(m, 3, 3)``, float32.
    triangles: np.ndarray
    #: Stored facet normals, shape ``(m, 3)``, float32.
    normals: np.ndarray
    file_format: str
    header: str
    file_bytes: int

    @property
    def triangle_count(self) -> int:
        return int(self.triangles.shape[0])


def read_stl(path: str | os.PathLike[str]) -> StlData:
    """Read a binary or ASCII STL file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise StlReadError(f"File not found: {file_path}")
    size = file_path.stat().st_size
    try:
        with open(file_path, "rb") as handle:
            head = handle.read(STL_HEADER_BYTES + 4)
            if len(head) == STL_HEADER_BYTES + 4:
                count = int(np.frombuffer(head[STL_HEADER_BYTES:], dtype="<u4")[0])
                if STL_HEADER_BYTES + 4 + count * STL_RECORD.itemsize == size:
                    records = np.fromfile(handle, dtype=STL_RECORD, count=count)
                    if records.shape[0] != count:
                        raise StlReadError(f"{file_path.name} is truncated.")
                    return StlData(
                        triangles=np.ascontiguousarray(records["corners"]),
                        normals=np.ascontiguousarray(records["normal"]),
                        file_format="binary",
                        header=head[:STL_HEADER_BYTES].decode("ascii", errors="replace").strip(),
                        file_bytes=size,
                    )
            handle.seek(0)
            content = handle.read()
    except OSError as exc:
        raise StlReadError(f"Cannot read {file_path}: {exc}") from exc

    if not content.lstrip().startswith(b"solid"):
        raise StlReadError(
            f"{file_path.name} is not a valid STL: the size does not match a binary STL and "
            "the content is not ASCII STL."
        )
    try:
        corners = np.array(_ASCII_VERTEX.findall(content), dtype="S").astype(np.float64)
        normals = np.array(_ASCII_NORMAL.findall(content), dtype="S").astype(np.float64)
    except ValueError as exc:
        raise StlReadError(f"{file_path.name} contains a malformed number: {exc}") from exc
    if corners.size == 0 or corners.shape[0] % 3 != 0:
        raise StlReadError(f"{file_path.name}: the vertex count is not a multiple of three.")
    triangles = corners.reshape(-1, 3, 3).astype(np.float32)
    if normals.shape[0] != triangles.shape[0]:
        raise StlReadError(f"{file_path.name}: facet and normal counts differ.")
    first_line = content.lstrip().split(b"\n", 1)[0]
    return StlData(
        triangles=triangles,
        normals=normals.astype(np.float32),
        file_format="ascii",
        header=first_line.decode("ascii", errors="replace").strip(),
        file_bytes=size,
    )


def weld_triangles(triangles: np.ndarray) -> TriangleMesh:
    """Rebuild an indexed mesh from a triangle soup by merging exactly equal corners."""
    points = np.ascontiguousarray(triangles.reshape(-1, 3))
    if points.shape[0] == 0:
        return TriangleMesh(np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32))
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
    ordered = points[order]
    is_new = np.empty(ordered.shape[0], dtype=bool)
    is_new[0] = True
    np.any(ordered[1:] != ordered[:-1], axis=1, out=is_new[1:])
    vertices = ordered[is_new].astype(np.float64)
    del ordered
    dtype = index_dtype(vertices.shape[0])
    index_sorted = np.cumsum(is_new, dtype=dtype)
    index_sorted -= 1
    del is_new
    inverse = np.empty(points.shape[0], dtype=dtype)
    inverse[order] = index_sorted
    del order, index_sorted
    return TriangleMesh(np.ascontiguousarray(vertices), inverse.reshape(-1, 3))
