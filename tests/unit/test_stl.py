"""STL writing, reading, welding and export verification."""

from __future__ import annotations

import numpy as np
import pytest
from support import cube, random_heights, relief

from photo_to_relief.core.errors import ExportError, OperationCancelled
from photo_to_relief.core.progress import CancellationToken, TaskContext
from photo_to_relief.exporters.stl_exporter import binary_header, write_ascii_stl, write_binary_stl
from photo_to_relief.exporters.stl_reader import StlReadError, read_stl, weld_triangles
from photo_to_relief.exporters.verification import VerificationLevel, verify_stl_export
from photo_to_relief.geometry.mesh import TriangleMesh
from photo_to_relief.mesh.validation import validate_mesh


def test_binary_layout(tmp_path):
    mesh = cube(10.0)
    info = write_binary_stl(mesh, tmp_path / "cube.stl")
    raw = (tmp_path / "cube.stl").read_bytes()
    assert info.file_bytes == len(raw) == 84 + 50 * 12
    assert not raw.startswith(b"solid"), "a binary STL must not look like ASCII"
    assert b"UNITS=mm" in raw[:80]
    assert int.from_bytes(raw[80:84], "little") == 12
    assert not (tmp_path / "cube.stl.partial").exists()


def test_header_is_always_80_ascii_bytes():
    for note in ("", "x" * 500, "ölçü"):
        header = binary_header(note)
        assert len(header) == 80 and header.isascii()


def test_binary_round_trip_is_exact_in_float32(tmp_path):
    mesh = relief(random_heights(24, 31), width_mm=123.456).mesh
    write_binary_stl(mesh, tmp_path / "r.stl")
    data = read_stl(tmp_path / "r.stl")
    assert data.file_format == "binary" and data.triangle_count == mesh.n_faces
    assert np.array_equal(data.triangles, mesh.vertices[mesh.faces].astype(np.float32))
    lengths = np.linalg.norm(data.normals.astype(np.float64), axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-6)


def test_ascii_round_trip_is_exact_in_float32(tmp_path):
    mesh = relief(random_heights(9, 12), width_mm=77.7).mesh
    info = write_ascii_stl(mesh, tmp_path / "a.stl")
    text = (tmp_path / "a.stl").read_text(encoding="ascii")
    assert text.startswith("solid photo_to_relief_mm\n") and text.rstrip().endswith("endsolid photo_to_relief_mm")
    assert text.count("facet normal") == mesh.n_faces == info.triangle_count
    data = read_stl(tmp_path / "a.stl")
    assert data.file_format == "ascii"
    assert np.array_equal(data.triangles, mesh.vertices[mesh.faces].astype(np.float32))


def test_weld_restores_the_indexed_mesh(tmp_path):
    mesh = relief(random_heights(15, 11), width_mm=40.0).mesh
    write_binary_stl(mesh, tmp_path / "w.stl")
    welded = weld_triangles(read_stl(tmp_path / "w.stl").triangles)
    assert welded.n_vertices == mesh.n_vertices and welded.n_faces == mesh.n_faces
    report = validate_mesh(welded)
    assert report.is_valid and report.is_watertight and report.is_manifold is True


@pytest.mark.parametrize("ascii_format", [False, True])
def test_verification_passes_for_a_correct_export(tmp_path, ascii_format):
    mesh = relief(random_heights(20, 20), width_mm=300.0).mesh
    path = tmp_path / "v.stl"
    (write_ascii_stl if ascii_format else write_binary_stl)(mesh, path)
    result = verify_stl_export(path, mesh, level=VerificationLevel.FULL)
    assert result.passed, result.summary_lines()
    assert result.dimensions_read_mm[0] == pytest.approx(300.0, abs=result.dimension_tolerance_mm)
    assert result.dimension_tolerance_mm < 1e-3
    assert result.max_rounding_mm < 1e-4
    assert result.revalidation is not None and result.revalidation.is_watertight
    assert result.to_dict()["unit"] == "mm"


def test_quick_verification_skips_the_weld(tmp_path):
    mesh = cube()
    write_binary_stl(mesh, tmp_path / "q.stl")
    result = verify_stl_export(tmp_path / "q.stl", mesh, level=VerificationLevel.QUICK)
    assert result.passed and result.revalidation is None


def test_verification_catches_a_scaled_file(tmp_path):
    """A file written in the wrong unit (here: inches) must not pass as the model."""
    mesh = cube(25.4)
    scaled = TriangleMesh(mesh.vertices / 25.4, mesh.faces)
    write_binary_stl(scaled, tmp_path / "inch.stl")
    result = verify_stl_export(tmp_path / "inch.stl", mesh)
    assert not result.passed
    failed = {c.name for c in result.checks if c.status.value == "failed"}
    assert {"coordinates_identical", "dimensions", "volume"} <= failed


def test_verification_catches_a_different_model_and_a_missing_file(tmp_path):
    write_binary_stl(cube(), tmp_path / "other.stl")
    bigger = relief(random_heights(5, 5), width_mm=10.0).mesh
    assert not verify_stl_export(tmp_path / "other.stl", bigger).passed
    missing = verify_stl_export(tmp_path / "nope.stl", cube())
    assert not missing.passed and missing.checks[0].name == "file_readable"


def test_verification_catches_a_corrupted_file(tmp_path):
    mesh = cube()
    path = tmp_path / "c.stl"
    write_binary_stl(mesh, path)
    raw = bytearray(path.read_bytes())
    raw[84 + 12 + 2] ^= 0xFF  # damage one coordinate of the first triangle
    path.write_bytes(bytes(raw))
    assert not verify_stl_export(path, mesh).passed


@pytest.mark.parametrize(
    "content",
    [b"", b"short", b"\x00" * 84 + b"\x01\x02", b"x" * 80 + (5).to_bytes(4, "little") + b"\x00" * 60,
     b"solid broken\nfacet normal 0 0 1\nouter loop\nvertex 0 0 zero\n"],
)
def test_reader_rejects_malformed_files(tmp_path, content):
    path = tmp_path / "bad.stl"
    path.write_bytes(content)
    with pytest.raises(StlReadError):
        read_stl(path)


def test_exporter_refuses_unwritable_geometry(tmp_path):
    empty = TriangleMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))
    with pytest.raises(ExportError, match="no triangles"):
        write_binary_stl(empty, tmp_path / "e.stl")
    bad = cube()
    bad.vertices[0, 0] = np.inf
    with pytest.raises(ExportError, match="NaN or infinite"):
        write_binary_stl(bad, tmp_path / "e.stl")
    huge = cube(1e39)
    with pytest.raises(ExportError, match="32-bit"):
        write_binary_stl(huge, tmp_path / "e.stl")
    assert list(tmp_path.iterdir()) == []


def test_cancelled_export_leaves_no_file(tmp_path):
    mesh = relief(random_heights(40, 40), width_mm=50.0).mesh
    token = CancellationToken()
    calls = {"n": 0}

    def callback(fraction: float, message: str) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            token.cancel()

    with pytest.raises(OperationCancelled):
        write_binary_stl(mesh, tmp_path / "cancel.stl", ctx=TaskContext(callback, token), chunk_faces=100)
    assert list(tmp_path.iterdir()) == [], "no partial STL may remain after cancellation"


def test_export_does_not_overwrite_on_failure(tmp_path):
    path = tmp_path / "keep.stl"
    write_binary_stl(cube(), path)
    before = path.read_bytes()
    token = CancellationToken()
    token.cancel()
    with pytest.raises(OperationCancelled):
        write_binary_stl(cube(20.0), path, ctx=TaskContext(None, token))
    assert path.read_bytes() == before
