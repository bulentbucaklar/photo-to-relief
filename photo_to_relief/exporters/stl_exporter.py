"""STL writer.

STL stores 32-bit floats and no unit. photo-to-relief writes coordinates in
millimetres exactly as they are in the mesh (rounded to float32, never scaled or
moved) and records ``UNITS=mm`` in the binary header as a courtesy to readers that
look for it.

Files are written to ``<name>.partial`` and renamed when complete, so a cancelled or
failed export never leaves a truncated STL behind.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from photo_to_relief import __version__
from photo_to_relief.core.errors import ExportError, OperationCancelled
from photo_to_relief.core.progress import TaskContext, null_context
from photo_to_relief.geometry.mesh import TriangleMesh

#: One binary STL record: normal, three corners, attribute word. 50 bytes, unpadded.
STL_RECORD = np.dtype([("normal", "<f4", (3,)), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])
STL_HEADER_BYTES = 80
STL_MAX_TRIANGLES = 2**32 - 1
DEFAULT_CHUNK_FACES = 1 << 19

assert STL_RECORD.itemsize == 50


@dataclass(frozen=True)
class StlWriteInfo:
    path: Path
    file_format: str
    triangle_count: int
    file_bytes: int


def binary_header(note: str = "") -> bytes:
    """80-byte header. Must not begin with ``solid`` (that marks ASCII STL)."""
    text = f"photo-to-relief {__version__} binary STL UNITS=mm {note}".strip()
    encoded = text.encode("ascii", errors="replace")[:STL_HEADER_BYTES]
    return encoded.ljust(STL_HEADER_BYTES, b" ")


def _check_exportable(mesh: TriangleMesh) -> None:
    if mesh.n_faces == 0:
        raise ExportError("The mesh has no triangles to export.")
    if mesh.n_faces > STL_MAX_TRIANGLES:
        raise ExportError(f"STL cannot hold more than {STL_MAX_TRIANGLES:,} triangles.")
    if not bool(np.isfinite(mesh.vertices).all()):
        raise ExportError("The mesh contains NaN or infinite coordinates.")
    if float(np.abs(mesh.vertices).max()) > float(np.finfo(np.float32).max):
        raise ExportError("Coordinates exceed the range of 32-bit floats used by STL.")


def float32_triangles(mesh: TriangleMesh, part: slice) -> np.ndarray:
    """Corner coordinates of ``mesh.faces[part]`` rounded to float32, shape ``(k, 3, 3)``."""
    return mesh.vertices[mesh.faces[part]].astype(np.float32)


def stored_normals(triangles: np.ndarray) -> np.ndarray:
    """Unit normals of float32 triangles, from the coordinates as stored.

    Computed in float64 from the already-rounded corners so the normal matches the
    geometry in the file. Zero-area triangles get a zero normal.
    """
    corners = triangles.astype(np.float64)
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.sqrt(np.einsum("ij,ij->i", cross, cross))
    valid = length > 0.0
    cross[valid] /= length[valid, np.newaxis]
    cross[~valid] = 0.0
    return cross.astype(np.float32)


def _finish(temporary: Path, target: Path) -> None:
    os.replace(temporary, target)


def write_binary_stl(
    mesh: TriangleMesh,
    path: str | os.PathLike[str],
    *,
    header_note: str = "",
    ctx: TaskContext | None = None,
    chunk_faces: int = DEFAULT_CHUNK_FACES,
) -> StlWriteInfo:
    """Write ``mesh`` as binary STL in millimetres."""
    ctx = ctx or null_context()
    _check_exportable(mesh)
    target = Path(path)
    temporary = target.with_name(target.name + ".partial")
    count = mesh.n_faces
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "wb") as handle:
            handle.write(binary_header(header_note))
            handle.write(np.uint32(count).tobytes())
            for start in range(0, count, chunk_faces):
                ctx.report(start / count, "Writing STL")
                part = slice(start, min(start + chunk_faces, count))
                triangles = float32_triangles(mesh, part)
                records = np.zeros(triangles.shape[0], dtype=STL_RECORD)
                records["normal"] = stored_normals(triangles)
                records["corners"] = triangles
                handle.write(records.tobytes())
            handle.flush()
            os.fsync(handle.fileno())
        _finish(temporary, target)
    except OperationCancelled:
        raise
    except OSError as exc:
        raise ExportError(f"Cannot write {target}: {exc}") from exc
    finally:
        if temporary.exists():
            temporary.unlink()
    ctx.report(1.0, "STL written")
    return StlWriteInfo(target, "binary", count, target.stat().st_size)


def write_ascii_stl(
    mesh: TriangleMesh,
    path: str | os.PathLike[str],
    *,
    solid_name: str = "photo_to_relief_mm",
    ctx: TaskContext | None = None,
    chunk_faces: int = 1 << 15,
) -> StlWriteInfo:
    """Write ``mesh`` as ASCII STL in millimetres.

    Coordinates use nine significant digits, enough to reproduce every float32
    exactly. ASCII files are about five times larger than binary; use them for
    inspection and for software that needs them.
    """
    ctx = ctx or null_context()
    _check_exportable(mesh)
    if not solid_name.isascii() or any(ch.isspace() for ch in solid_name):
        raise ExportError("The ASCII STL solid name must be ASCII without spaces.")
    target = Path(path)
    temporary = target.with_name(target.name + ".partial")
    count = mesh.n_faces
    template = (
        "facet normal %.9g %.9g %.9g\n"
        " outer loop\n"
        "  vertex %.9g %.9g %.9g\n"
        "  vertex %.9g %.9g %.9g\n"
        "  vertex %.9g %.9g %.9g\n"
        " endloop\n"
        "endfacet\n"
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "w", encoding="ascii", newline="\n") as handle:
            handle.write(f"solid {solid_name}\n")
            for start in range(0, count, chunk_faces):
                ctx.report(start / count, "Writing ASCII STL")
                part = slice(start, min(start + chunk_faces, count))
                triangles = float32_triangles(mesh, part)
                rows = np.concatenate(
                    (stored_normals(triangles), triangles.reshape(-1, 9)), axis=1
                ).astype(np.float64)
                handle.write("".join(template % tuple(row) for row in rows.tolist()))
            handle.write(f"endsolid {solid_name}\n")
            handle.flush()
            os.fsync(handle.fileno())
        _finish(temporary, target)
    except OperationCancelled:
        raise
    except OSError as exc:
        raise ExportError(f"Cannot write {target}: {exc}") from exc
    finally:
        if temporary.exists():
            temporary.unlink()
    ctx.report(1.0, "STL written")
    return StlWriteInfo(target, "ascii", count, target.stat().st_size)
