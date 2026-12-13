"""The mandatory synthetic geometry tests (specification section 17, tests 1 to 9).

Each test builds a height map whose correct geometry is known in closed form and
compares the generated solid with that, not with a stored reference file.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from support import field, random_heights, relief, write_image

from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile
from photo_to_relief.core.configuration.parameters import (
    BorderLevel,
    DiagonalMode,
    GeometryMode,
    HeightAdjustments,
    MeshQuality,
    ReliefParameters,
)
from photo_to_relief.core.errors import ExportError, ParameterError, ResourceLimitError
from photo_to_relief.core.severity import Severity
from photo_to_relief.exporters.stl_reader import read_stl, weld_triangles
from photo_to_relief.exporters.verification import VerificationLevel
from photo_to_relief.geometry.normals import face_normals
from photo_to_relief.geometry.relief_builder import build_relief
from photo_to_relief.heightmap.loader import load_height_map
from photo_to_relief.mesh.analysis import top_surface_volume
from photo_to_relief.mesh.validation import CheckStatus, validate_mesh
from photo_to_relief.pipeline.relief_pipeline import export_stl, generate_relief

trimesh = pytest.importorskip("trimesh")

MODES = [
    {"mode": GeometryMode.POSITIVE, "relief_height_mm": 10.0, "base_thickness_mm": 5.0},
    {"mode": GeometryMode.SOLID, "relief_height_mm": 12.0, "total_thickness_mm": 36.0},
    {"mode": GeometryMode.NEGATIVE, "max_cut_depth_mm": 9.0, "total_thickness_mm": 36.0},
]
MODE_IDS = ["positive", "solid", "negative"]


def top_face_count(model) -> int:
    return 2 * (model.axes.n_rows - 1) * (model.axes.n_cols - 1)


# ============================================================================= Test 1: flat


@pytest.mark.parametrize("value", [0, 1, 32768, 65534, 65535])
def test_1_flat_height_map_gives_a_perfectly_flat_surface(value):
    model = relief(np.full((37, 53), value, dtype=np.uint16),
                   width_mm=300.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    z = model.z_top
    expected = 5.0 + float(np.float32(value) / np.float32(65535.0)) * 10.0
    assert z.min() == z.max() == expected, "the surface is not exactly flat"
    normals = face_normals(model.mesh.vertices, model.mesh.faces[: top_face_count(model)])
    assert np.array_equal(normals, np.tile([0.0, 0.0, 1.0], (normals.shape[0], 1)))
    report = validate_mesh(model.mesh)
    assert report.is_valid
    assert report.volume_mm3 == pytest.approx(300.0 * model.height_mm * expected, rel=1e-12)
    assert report.dimensions[2] == expected


def test_1_flat_extremes_hit_base_and_top_exactly():
    black = relief(np.zeros((4, 4), np.uint16), width_mm=50.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    white = relief(np.full((4, 4), 65535, np.uint16), width_mm=50.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    assert black.z_top.max() == 5.0 and white.z_top.min() == 15.0


# ============================================================================= Test 2: ramp


def test_2_exact_linear_gradient_gives_an_exact_plane():
    cols, rows = 257, 129  # c / 256 is exactly representable in float32
    ramp = np.tile(np.arange(cols, dtype=np.float32) / np.float32(cols - 1), (rows, 1))
    model = relief(ramp, width_mm=256.0, relief_height_mm=8.0, base_thickness_mm=2.0)
    x = model.mesh.vertices[: rows * cols, 0]
    z = model.mesh.vertices[: rows * cols, 2]
    assert np.abs(z - (2.0 + 8.0 * x / 256.0)).max() < 1e-12
    assert z.min() == 2.0 and z.max() == 10.0

    normals = face_normals(model.mesh.vertices, model.mesh.faces[: top_face_count(model)])
    slope = 8.0 / 256.0
    expected = np.array([-slope, 0.0, 1.0]) / math.hypot(slope, 1.0)
    assert np.abs(normals - expected).max() < 1e-12, "a plane must have one normal"

    report = validate_mesh(model.mesh)
    assert report.volume_mm3 == pytest.approx(256.0 * model.height_mm * (2.0 + 4.0), rel=1e-12)


def test_2_16bit_gradient_matches_prediction_within_quantisation():
    cols, rows = 1000, 20
    levels = np.rint(np.linspace(0.0, 65535.0, cols)).astype(np.uint16)
    model = relief(np.tile(levels, (rows, 1)), width_mm=300.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    z = model.z_top
    assert np.array_equal(z, np.tile(z[0], (rows, 1))), "all rows of a horizontal ramp must be identical"
    predicted_from_integers = 5.0 + levels.astype(np.float64) / 65535.0 * 10.0
    assert np.abs(z[0] - predicted_from_integers).max() < 1e-6
    ideal_line = 5.0 + 10.0 * model.axes.xs / 300.0
    assert np.abs(z[0] - ideal_line).max() <= 0.5 * 10.0 / 65535.0 + 1e-6, "deviation exceeds half a 16-bit step"
    assert np.all(np.diff(z[0]) > 0.0), "the ramp must rise monotonically"


@pytest.mark.parametrize("direction", ["x", "y", "diagonal"])
def test_2_ramp_direction_and_image_orientation(direction):
    """Bright side of the image must be the high side of the model, unmirrored."""
    cols, rows = 65, 33
    gx = np.tile(np.arange(cols, dtype=np.float32) / (cols - 1), (rows, 1))
    gy = np.tile((np.arange(rows, dtype=np.float32) / (rows - 1))[:, None], (1, cols))  # bright at the bottom row
    heights = {"x": gx, "y": gy, "diagonal": (gx + gy) / 2}[direction]
    model = relief(heights, width_mm=128.0, relief_height_mm=10.0, base_thickness_mm=1.0)
    top = model.mesh.vertices[: rows * cols]
    highest = top[np.argmax(top[:, 2])]
    if direction in ("x", "diagonal"):
        assert highest[0] == 128.0, "image right must be model +X"
    if direction in ("y", "diagonal"):
        assert highest[1] == 0.0, "image bottom must be model Y = 0"


# ============================================================================= Test 3: circular


def paraboloid(size: int) -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, size)  # multiples of 1/128 for size 257: exactly symmetric
    x, y = np.meshgrid(axis, axis)
    return np.clip(1.0 - (x * x + y * y), 0.0, 1.0).astype(np.float32)


def test_3_circular_profile_keeps_peak_height_and_symmetry():
    size = 257
    model = relief(paraboloid(size), width_mm=200.0, relief_height_mm=20.0, base_thickness_mm=4.0,
                   diagonal=DiagonalMode.FIXED)
    z = model.z_top
    assert z.max() == 24.0, "peak must be exactly base + relief height"
    assert z[size // 2, size // 2] == 24.0, "peak must sit in the centre"
    centre_vertex = model.mesh.vertices[(size // 2) * size + size // 2]
    assert tuple(centre_vertex) == (100.0, 100.0, 24.0)
    assert z.min() == 4.0
    assert np.array_equal(z, z[:, ::-1]), "left-right symmetry lost"
    assert np.array_equal(z, z[::-1, :]), "top-bottom symmetry lost"
    assert np.array_equal(z, z.T), "diagonal symmetry lost"

    # Radial symmetry: equal radius -> equal height.
    xs, ys = np.meshgrid(model.axes.xs - 100.0, model.axes.ys - 100.0)
    radius = np.hypot(xs, ys)
    inside = radius <= 100.0
    assert np.abs(z[inside] - (4.0 + 20.0 * (1.0 - (radius[inside] / 100.0) ** 2))).max() < 1e-5

    report = validate_mesh(model.mesh)
    analytic = 200.0 * 200.0 * 4.0 + 20.0 * (math.pi / 2.0) * 100.0**2
    assert report.volume_mm3 == pytest.approx(analytic, rel=2e-4)
    assert report.volume_mm3 == pytest.approx(top_surface_volume(model.axes.xs, model.axes.ys, z), rel=1e-4)


def test_3_adaptive_diagonals_keep_mirror_symmetry_of_the_solid():
    model = relief(paraboloid(65), width_mm=64.0, relief_height_mm=10.0, base_thickness_mm=2.0)
    mesh = model.mesh
    mirrored = mesh.copy()
    mirrored.vertices[:, 0] = 64.0 - mirrored.vertices[:, 0]
    mirrored.faces = np.ascontiguousarray(mirrored.faces[:, ::-1])
    assert validate_mesh(mirrored).volume_mm3 == pytest.approx(validate_mesh(mesh).volume_mm3, rel=1e-12)


# ============================================================================= Test 4: dimensions


@pytest.mark.parametrize("width", [300.0, 123.456, 1000.0, 2440.0, 12.5])
def test_4_requested_width_is_the_bounding_box_width(width, tmp_path):
    model = relief(random_heights(40, 60), width_mm=width)
    low, high = model.mesh.bounds()
    assert low[0] == 0.0 and high[0] == width, "width must be exact in the model"
    assert low[1] == 0.0 and high[1] == pytest.approx(width * 40 / 60, rel=1e-15)
    assert model.aspect_preserved

    result = generate_relief(field(random_heights(40, 60)), ReliefParameters(width_mm=width),
                             MDF_36.with_changes(stock_thickness_mm=100.0, max_machining_depth_mm=95.0))
    export = export_stl(result, tmp_path / "dims.stl")
    assert export.verified
    points = read_stl(tmp_path / "dims.stl").triangles.reshape(-1, 3).astype(np.float64)
    tolerance = export.verification.dimension_tolerance_mm
    assert tolerance <= 2e-3, "tolerance must stay far below machining accuracy"
    assert points[:, 0].max() - points[:, 0].min() == pytest.approx(width, abs=tolerance)
    assert points[:, 1].max() - points[:, 1].min() == pytest.approx(width * 40 / 60, abs=tolerance)


def test_4_300_mm_is_exactly_300_mm_in_the_stl(tmp_path):
    result = generate_relief(field(random_heights(30, 30)), ReliefParameters(width_mm=300.0))
    export_stl(result, tmp_path / "w300.stl")
    x = read_stl(tmp_path / "w300.stl").triangles[:, :, 0]
    assert float(x.max()) - float(x.min()) == 300.0


def test_4_aspect_ratio_and_independent_scaling():
    heights = random_heights(200, 300)
    kept = relief(heights, width_mm=300.0)
    assert kept.height_mm == 200.0 and kept.aspect_preserved
    stretched = relief(heights, width_mm=300.0, height_mm=150.0)
    assert stretched.mesh.dimensions()[1] == 150.0
    assert not stretched.aspect_preserved
    assert any("Independent scaling" in note for note in stretched.notes)


@pytest.mark.parametrize("level", list(BorderLevel))
def test_4_border_stays_inside_the_overall_size(level):
    custom = 9.0 if level is BorderLevel.CUSTOM else None
    model = relief(random_heights(50, 80), width_mm=400.0, border_width_mm=25.0,
                   border_level=level, border_custom_z_mm=custom)
    dims = model.mesh.dimensions()
    assert dims[0] == 400.0
    assert model.height_mm == pytest.approx(25.0 * 2 + 350.0 * 50 / 80)
    assert dims[1] == pytest.approx(model.height_mm, rel=1e-15)
    z = model.z_top
    border_z = model.mapping.border_z_mm
    assert border_z == {BorderLevel.TOP: 15.0, BorderLevel.BACKGROUND: 5.0, BorderLevel.CUSTOM: 9.0}[level]
    frame = np.ones(z.shape, dtype=bool)
    frame[2:-2, 2:-2] = False
    assert np.all(z[frame] == border_z), "the frame must be flat"
    assert model.axes.xs[2] == 25.0 and model.axes.xs[-3] == 375.0, "relief must start exactly at the border"
    assert validate_mesh(model.mesh).is_valid


# ============================================================================= Test 5: 16-bit precision


def test_5_adjacent_16bit_levels_give_distinct_heights():
    levels = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    model = relief(levels, width_mm=255.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    z = np.sort(model.z_top.ravel())
    assert np.unique(z).size == 65536, "height data lost precision (8-bit would give 256 levels)"
    steps = np.diff(z)
    assert steps.min() > 0.0
    assert np.abs(steps - 10.0 / 65535.0).max() < 1e-6


def test_5_precision_survives_file_and_stl(tmp_path):
    levels = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    path = write_image(tmp_path / "levels16.png", levels)
    result = generate_relief(load_height_map(path),
                             ReliefParameters(width_mm=255.0, relief_height_mm=30.0, base_thickness_mm=5.0))
    assert result.inspection.source_bit_depth == 16
    export = export_stl(result, tmp_path / "levels16.stl")
    assert export.verified
    welded = weld_triangles(read_stl(tmp_path / "levels16.stl").triangles)
    top = welded.vertices[welded.vertices[:, 2] > 0.0]
    # float32 in the STL still separates every 16-bit level over a 30 mm range.
    assert np.unique(top[:, 2]).size == 65536


def test_5_a_single_16bit_step_is_resolved():
    heights = np.full((8, 8), 30000, dtype=np.uint16)
    heights[3, 4] = 30001
    model = relief(heights, width_mm=70.0, relief_height_mm=10.0, base_thickness_mm=5.0)
    step = model.z_top.max() - model.z_top.min()
    assert step == pytest.approx(10.0 / 65535.0, rel=1e-3)
    assert int(np.argmax(model.z_top)) == 3 * 8 + 4


# ============================================================================= Test 6: watertight


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("border", [0.0, 12.0])
@pytest.mark.parametrize("shape", [(2, 2), (48, 64), (3, 200)])
def test_6_generated_solid_is_watertight_and_manifold(mode, border, shape):
    model = relief(random_heights(*shape, seed=shape[0]), width_mm=300.0, border_width_mm=border, **mode)
    mesh = model.mesh
    report = validate_mesh(mesh, structural_guarantee="height grid")
    assert report.is_valid, "\n".join(report.summary_lines())
    assert report.is_watertight and report.is_manifold is True
    assert report.n_bodies == 1 and report.euler_characteristic == 2
    assert report.unchecked == [], "every check must have run"
    assert report.issues == []
    assert mesh.vertices[:, 2].min() == 0.0
    assert report.volume_mm3 > 0.0

    # Independent cross-check with a different library.
    other = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False, validate=False)
    assert other.is_watertight and other.is_winding_consistent and other.is_volume
    assert other.volume == pytest.approx(report.volume_mm3, rel=1e-9)
    assert other.area == pytest.approx(report.surface_area_mm2, rel=1e-9)
    assert other.euler_number == 2


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_6_mode_geometry_matches_its_definition(mode):
    heights = random_heights(30, 40)
    heights[0, 0], heights[-1, -1] = 0, 65535
    model = relief(heights, width_mm=200.0, **mode)
    z = model.z_top
    if mode["mode"] is GeometryMode.POSITIVE:
        assert (z.min(), z.max()) == (5.0, 15.0)
        assert z[0, 0] == 5.0 and z[-1, -1] == 15.0
    elif mode["mode"] is GeometryMode.SOLID:
        assert (z.min(), z.max()) == (24.0, 36.0)
        assert z[-1, -1] == 36.0, "the highest image value lies on the block face"
    else:
        assert (z.min(), z.max()) == (27.0, 36.0)
        assert z[0, 0] == 36.0, "black stays on the reference surface"
        assert z[-1, -1] == 27.0, "white is the deepest cut (inverted mapping)"


def test_6_negative_is_the_mirror_image_of_solid_in_z():
    heights = random_heights(20, 20)
    solid = relief(heights, width_mm=100.0, mode=GeometryMode.SOLID, relief_height_mm=9.0)
    negative = relief(heights, width_mm=100.0, mode=GeometryMode.NEGATIVE, max_cut_depth_mm=9.0)
    assert np.allclose(solid.z_top + negative.z_top, 36.0 + 27.0, atol=1e-12)


def test_6_inverting_the_height_map_swaps_the_extremes():
    heights = random_heights(10, 10)
    normal = relief(heights, width_mm=50.0)
    inverted = relief(heights, width_mm=50.0, adjustments=HeightAdjustments(invert=True))
    assert np.allclose(normal.z_top + inverted.z_top, 5.0 + 15.0, atol=1e-6)


# ============================================================================= Test 7: STL round trip


@pytest.mark.parametrize("ascii_format", [False, True], ids=["binary", "ascii"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_7_stl_round_trip(tmp_path, mode, ascii_format):
    result = generate_relief(field(random_heights(60, 90)),
                             ReliefParameters(width_mm=300.0, border_width_mm=10.0, **mode))
    mesh = result.model.mesh
    path = tmp_path / "round_trip.stl"
    export = export_stl(result, path, ascii_format=ascii_format, level=VerificationLevel.FULL)
    assert export.verified, "\n".join(export.summary_lines())

    # Independent re-read, not through the verification code path.
    data = read_stl(path)
    assert data.triangle_count == mesh.n_faces
    assert np.array_equal(data.triangles, mesh.vertices[mesh.faces].astype(np.float32))
    reopened = weld_triangles(data.triangles)
    report = validate_mesh(reopened)
    assert report.is_valid and report.is_watertight and report.is_manifold is True
    assert reopened.n_vertices == mesh.n_vertices
    original = result.inspection.mesh
    assert report.volume_mm3 == pytest.approx(original.volume_mm3, rel=1e-6)
    assert report.surface_area_mm2 == pytest.approx(original.surface_area_mm2, rel=1e-6)
    assert report.dimensions == pytest.approx(original.dimensions, abs=1e-3)
    assert report.dimensions[0] == 300.0

    other = trimesh.load(path, file_type="stl", process=True)
    assert other.is_watertight
    assert other.volume == pytest.approx(original.volume_mm3, rel=1e-6)
    assert other.extents[0] == pytest.approx(300.0, abs=1e-3)


def test_7_export_is_refused_for_invalid_or_preview_geometry(tmp_path):
    result = generate_relief(field(random_heights(20, 20)), ReliefParameters(width_mm=50.0))
    result.model.mesh.faces = np.ascontiguousarray(result.model.mesh.faces[:-1])  # tear a hole
    from photo_to_relief.pipeline.inspection import inspect_model
    result.inspection = inspect_model(result.model, MDF_36)
    assert not result.inspection.export_allowed
    with pytest.raises(ExportError, match="failed validation"):
        export_stl(result, tmp_path / "bad.stl")
    assert not (tmp_path / "bad.stl").exists()

    preview = generate_relief(field(random_heights(200, 200)), ReliefParameters(
        width_mm=50.0, mesh_quality=MeshQuality.PREVIEW, preview_max_triangles=2000))
    assert preview.model.plan.resampled
    with pytest.raises(ExportError, match="preview resolution"):
        export_stl(preview, tmp_path / "preview.stl")


# ============================================================================= Test 8: determinism


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_8_identical_input_gives_identical_geometry(mode, tmp_path):
    heights = random_heights(70, 50, seed=21)
    params = ReliefParameters(width_mm=210.0, border_width_mm=7.5, smoothing_sigma_mm=0.4,
                              adjustments=HeightAdjustments(gamma=1.7), **mode)
    first = generate_relief(field(heights), params)
    second = generate_relief(field(heights.copy()), ReliefParameters.from_dict(params.to_dict()))
    assert first.model.mesh.content_hash() == second.model.mesh.content_hash()
    assert first.inspection.mesh_sha256 == second.inspection.mesh_sha256
    assert np.array_equal(first.model.mesh.vertices, second.model.mesh.vertices)
    assert np.array_equal(first.model.mesh.faces, second.model.mesh.faces)

    export_stl(first, tmp_path / "a.stl")
    export_stl(second, tmp_path / "b.stl")
    assert (tmp_path / "a.stl").read_bytes() == (tmp_path / "b.stl").read_bytes(), "STL bytes differ"


def test_8_resampled_geometry_is_deterministic_too():
    heights = random_heights(90, 120, seed=5)
    params = ReliefParameters(width_mm=120.0, mesh_quality=MeshQuality.TARGET_PITCH, target_pitch_mm=0.7)
    hashes = {build_relief(field(heights), params).mesh.content_hash() for _ in range(3)}
    assert len(hashes) == 1


def test_8_any_parameter_change_changes_the_fingerprint():
    heights = random_heights(20, 20)
    base = relief(heights, width_mm=100.0).mesh.content_hash()
    assert relief(heights, width_mm=100.0001).mesh.content_hash() != base
    assert relief(heights, width_mm=100.0, relief_height_mm=10.0001).mesh.content_hash() != base
    changed = heights.copy()
    changed[7, 7] ^= 1
    assert relief(changed, width_mm=100.0).mesh.content_hash() != base


# ============================================================================= Test 9: material limits


def carve(depth: float, material: MaterialProfile = MDF_36):
    heights = random_heights(30, 30)
    heights[0, 0], heights[-1, -1] = 0, 65535
    # 60 mm over 30 samples: about 2 mm vertex spacing, finer than the default 3 mm tool.
    params = ReliefParameters(width_mm=60.0, mode=GeometryMode.NEGATIVE,
                              total_thickness_mm=material.stock_thickness_mm, max_cut_depth_mm=depth)
    return generate_relief(field(heights), params, material)


def test_9_cut_leaving_too_little_material_is_detected():
    result = carve(32.0)  # 36 mm stock: 4 mm left, minimum is 6 mm; depth limit is 30 mm
    cnc = result.inspection.cnc
    codes = {f.code: f.severity for f in cnc.findings}
    assert not cnc.material_limits_ok
    assert codes["remaining_too_thin"] is Severity.ERROR
    assert codes["depth_exceeds_limit"] is Severity.ERROR
    assert cnc.remaining_thickness_mm == pytest.approx(4.0)
    assert cnc.required_depth_mm == pytest.approx(32.0)
    # The same model is a perfectly valid mesh: watertight does not mean machinable.
    assert result.inspection.mesh.is_valid and result.inspection.mesh.is_watertight
    verdicts = "\n".join(result.inspection.verdict_lines())
    assert "Mesh validity: VALID" in verdicts and "MATERIAL LIMITS VIOLATED" in verdicts


def test_9_cut_inside_the_limits_passes_but_is_not_called_manufacturable():
    result = carve(20.0)
    cnc = result.inspection.cnc
    assert cnc.material_limits_ok and not cnc.has_warnings
    text = result.inspection.to_text()
    assert "NOT FULLY EVALUATED" in text
    assert "manufacturable" not in text.lower().replace("manufacturability", "")


def test_9_safety_margin_band_is_a_warning():
    cnc = carve(29.5).inspection.cnc  # 6.5 mm left: above 6, inside the 1 mm margin
    assert cnc.material_limits_ok and cnc.has_warnings


def test_9_limits_follow_the_configured_stock():
    thin = MaterialProfile(stock_thickness_mm=18.0, max_machining_depth_mm=14.0, min_remaining_thickness_mm=4.0)
    assert carve(12.0, thin).inspection.cnc.material_limits_ok
    assert not carve(15.0, thin).inspection.cnc.material_limits_ok
    too_thick = generate_relief(field(random_heights(10, 10)),
                                ReliefParameters(width_mm=50.0, mode=GeometryMode.POSITIVE,
                                                 base_thickness_mm=30.0, relief_height_mm=10.0))
    assert "model_exceeds_stock" in {f.code for f in too_thick.inspection.cnc.findings}


def test_9_geometry_that_would_cut_through_is_refused_outright():
    with pytest.raises(ParameterError, match="pass through"):
        relief(random_heights(5, 5), width_mm=10.0, mode=GeometryMode.NEGATIVE,
               total_thickness_mm=36.0, max_cut_depth_mm=36.0)


# ============================================================================= pipeline behaviour


def test_defaults_produce_a_model_without_any_material_finding():
    heights = random_heights(120, 120)
    heights[0, 0], heights[-1, -1] = 0, 65535
    result = generate_relief(field(heights), ReliefParameters(width_mm=200.0))
    cnc = result.inspection.cnc
    assert cnc.material_limits_ok and not cnc.has_warnings
    assert cnc.model_thickness_mm == 36.0 and cnc.facing_allowance_mm == 0.0
    assert result.inspection.mesh.is_valid


def test_inspection_report_states_units_source_and_three_verdicts():
    result = generate_relief(field(random_heights(25, 40)), ReliefParameters(width_mm=300.0))
    text = result.inspection.to_text()
    assert "all lengths in mm" in text and "16-bit" in text and "40 x 25 px" in text
    assert [line[:2] for line in result.inspection.verdict_lines()] == ["1.", "2.", "3."]
    data = result.inspection.to_dict()
    assert data["unit"] == "mm" and data["mesh"]["valid"] and data["export_allowed"]
    assert result.inspection.mesh.status("self_intersections") is CheckStatus.PASSED


def test_memory_limit_stops_generation_without_reducing_quality():
    with pytest.raises(ResourceLimitError, match="Nothing was reduced automatically"):
        relief(random_heights(400, 400), width_mm=100.0, max_memory_bytes=1_000_000)


def test_resampling_is_reported_never_silent():
    heights = random_heights(100, 100)
    same = generate_relief(field(heights), ReliefParameters(width_mm=100.0))
    assert not same.model.plan.resampled and same.inspection.quality.ok
    assert same.model.mesh.n_vertices == 100 * 100 + 396 + 1
    coarse = generate_relief(field(heights), ReliefParameters(
        width_mm=100.0, mesh_quality=MeshQuality.TARGET_PITCH, target_pitch_mm=5.0))
    assert coarse.model.plan.resampled and not coarse.inspection.quality.ok
    assert any("coarser" in note for note in coarse.model.notes)


def test_smoothing_reduces_roughness_and_keeps_the_solid_valid():
    heights = random_heights(60, 60)
    rough = relief(heights, width_mm=60.0)
    smooth = relief(heights, width_mm=60.0, smoothing_sigma_mm=2.0)
    assert smooth.z_top.std() < 0.5 * rough.z_top.std()
    assert validate_mesh(smooth.mesh).is_valid
    assert any("smoothed" in note for note in smooth.notes)


def test_extreme_aspect_ratios_work():
    for shape in ((2, 500), (500, 2)):
        model = relief(random_heights(*shape), width_mm=100.0)
        assert validate_mesh(model.mesh).is_valid
