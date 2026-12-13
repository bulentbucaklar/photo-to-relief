"""Parameter validation, serialization, resolution planning, grid axes, height mapping."""

from __future__ import annotations

import json

import numpy as np
import pytest

from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile, ToolType
from photo_to_relief.core.configuration.parameters import (
    BorderLevel,
    DiagonalMode,
    GeometryMode,
    HeightAdjustments,
    MeshQuality,
    ReliefParameters,
)
from photo_to_relief.core.errors import ParameterError, ResourceLimitError, SettingsError
from photo_to_relief.geometry.grid_generator import build_axes
from photo_to_relief.geometry.height_conversion import height_mapping
from photo_to_relief.geometry.resolution import enforce_memory_limit, plan_resolution, solid_counts

# ----------------------------------------------------------------------------- parameters


def test_defaults_are_valid():
    ReliefParameters().validate()
    MDF_36.validate()


def test_default_parameters_fit_the_default_material():
    """Out of the box nothing may be flagged: defaults must not contradict each other."""
    defaults = ReliefParameters()
    assert defaults.mode is GeometryMode.SOLID
    assert defaults.total_thickness_mm == MDF_36.stock_thickness_mm
    assert defaults.relief_height_mm <= MDF_36.max_machining_depth_mm
    remaining = defaults.total_thickness_mm - defaults.relief_height_mm
    assert remaining >= MDF_36.min_remaining_thickness_mm + MDF_36.safe_margin_mm


def test_default_material_is_36_mm_mdf_on_a_3_axis_router():
    assert MDF_36.name == "MDF"
    assert MDF_36.stock_thickness_mm == 36.0
    assert "3-axis" in MDF_36.machine_type


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"width_mm": 0.0}, "width_mm"),
        ({"width_mm": float("nan")}, "width_mm"),
        ({"height_mm": -5.0}, "height_mm"),
        ({"relief_height_mm": 0.0}, "relief_height_mm"),
        ({"mode": GeometryMode.POSITIVE, "base_thickness_mm": 0.0, "background_elevation_mm": 0.0}, "closed solid"),
        ({"mode": GeometryMode.POSITIVE, "base_thickness_mm": -1.0}, "base_thickness_mm"),
        ({"mode": GeometryMode.SOLID, "relief_height_mm": 36.0}, "smaller than"),
        ({"mode": GeometryMode.NEGATIVE, "max_cut_depth_mm": 36.0}, "pass through"),
        ({"mode": GeometryMode.NEGATIVE, "background_depth_mm": 20.0}, "must not exceed"),
        ({"border_width_mm": 150.0}, "no room"),
        ({"border_width_mm": 5.0, "border_level": BorderLevel.CUSTOM}, "border_custom_z_mm"),
        ({"mesh_quality": MeshQuality.TARGET_PITCH}, "target_pitch_mm"),
        ({"smoothing_sigma_mm": -0.1}, "smoothing_sigma_mm"),
        ({"adjustments": HeightAdjustments(gamma=0.0)}, "gamma"),
        ({"adjustments": HeightAdjustments(in_black=0.9, in_white=0.1)}, "in_black"),
    ],
)
def test_invalid_parameters_are_named(changes, fragment):
    with pytest.raises(ParameterError, match=fragment):
        ReliefParameters().with_changes(**changes).validate()


def test_parameters_survive_json():
    params = ReliefParameters(
        width_mm=412.5,
        height_mm=None,
        mode=GeometryMode.NEGATIVE,
        max_cut_depth_mm=14.0,
        border_width_mm=10.0,
        border_level=BorderLevel.CUSTOM,
        border_custom_z_mm=30.0,
        mesh_quality=MeshQuality.TARGET_PITCH,
        target_pitch_mm=0.2,
        diagonal=DiagonalMode.FIXED,
        adjustments=HeightAdjustments(invert=True, gamma=1.8),
    )
    restored = ReliefParameters.from_dict(json.loads(json.dumps(params.to_dict())))
    assert restored == params

    material = MaterialProfile(stock_thickness_mm=18.0, tool_type=ToolType.V_BIT, min_detail_mm=0.8)
    assert MaterialProfile.from_dict(json.loads(json.dumps(material.to_dict()))) == material


def test_old_and_new_files_stay_readable():
    """Missing keys take defaults; unknown keys from a newer version are ignored."""
    restored = ReliefParameters.from_dict({"width_mm": 250.0, "field_added_in_the_future": 1})
    assert restored == ReliefParameters(width_mm=250.0)


def test_wrong_types_in_files_are_reported():
    with pytest.raises(SettingsError, match="width_mm"):
        ReliefParameters.from_dict({"width_mm": "wide"})
    with pytest.raises(SettingsError, match="mode"):
        ReliefParameters.from_dict({"mode": "sideways"})
    with pytest.raises(SettingsError):
        ReliefParameters.from_dict(["not", "an", "object"])


# ----------------------------------------------------------------------------- resolution


def test_source_quality_uses_one_vertex_per_sample():
    plan = plan_resolution(2000, 3000, 300.0, 200.0, ReliefParameters())
    assert (plan.relief_rows, plan.relief_cols) == (2000, 3000)
    assert not plan.resampled and not plan.upsampled
    assert plan.pitch_x_mm == pytest.approx(300.0 / 2999)
    assert plan.pitch_y_mm == pytest.approx(200.0 / 1999)
    assert plan.notes == ()


def test_solid_counts_formula():
    vertices, triangles = solid_counts(3, 4)
    assert vertices == 12 + 10 + 1
    assert triangles == 2 * 2 * 3 + 3 * 10
    plan = plan_resolution(3, 4, 30.0, 20.0, ReliefParameters())
    assert (plan.vertex_count, plan.triangle_count) == (vertices, triangles)
    assert plan.stl_bytes == 84 + 50 * triangles


def test_target_pitch_sets_spacing_and_reports_direction():
    coarse = plan_resolution(1000, 1000, 100.0, 100.0, ReliefParameters(
        mesh_quality=MeshQuality.TARGET_PITCH, target_pitch_mm=0.5))
    assert (coarse.relief_rows, coarse.relief_cols) == (201, 201)
    assert coarse.pitch_x_mm == pytest.approx(0.5)
    assert coarse.resampled and not coarse.upsampled
    assert any("coarser" in note for note in coarse.notes)

    fine = plan_resolution(100, 100, 100.0, 100.0, ReliefParameters(
        mesh_quality=MeshQuality.TARGET_PITCH, target_pitch_mm=0.25))
    assert fine.upsampled
    assert any("no additional detail" in note for note in fine.notes)


def test_preview_respects_budget_and_is_labelled():
    params = ReliefParameters(mesh_quality=MeshQuality.PREVIEW, preview_max_triangles=20_000)
    plan = plan_resolution(1000, 1500, 300.0, 200.0, params)
    assert 2 * (plan.relief_rows - 1) * (plan.relief_cols - 1) <= 20_000
    assert plan.relief_cols / plan.relief_rows == pytest.approx(1.5, rel=0.02)
    assert any("Preview" in note for note in plan.notes)
    small = plan_resolution(50, 50, 10.0, 10.0, params)
    assert not small.resampled, "a small height map needs no preview reduction"


def test_memory_limit_refuses_instead_of_reducing():
    plan = plan_resolution(4000, 4000, 400.0, 400.0, ReliefParameters())
    with pytest.raises(ResourceLimitError, match="Nothing was reduced automatically"):
        enforce_memory_limit(plan, 64 * 2**20)
    enforce_memory_limit(plan, 64 * 2**30)


# ----------------------------------------------------------------------------- grid axes


def test_axes_end_exactly_on_the_model_edges():
    axes = build_axes(300.0, 200.0, 2000, 3000)
    assert axes.xs[0] == 0.0 and axes.xs[-1] == 300.0
    assert axes.ys[0] == 200.0 and axes.ys[-1] == 0.0
    assert axes.xs.shape == (3000,) and axes.ys.shape == (2000,)
    assert np.all(np.diff(axes.xs) > 0) and np.all(np.diff(axes.ys) < 0)


def test_border_axes_keep_overall_size_and_exact_relief_edges():
    axes = build_axes(300.0, 200.0, 101, 201, border_width_mm=20.0)
    assert axes.n_cols == 205 and axes.n_rows == 105
    assert axes.xs[0] == 0.0 and axes.xs[-1] == 300.0
    assert axes.ys[0] == 200.0 and axes.ys[-1] == 0.0
    relief_x = axes.xs[axes.relief_cols]
    relief_y = axes.ys[axes.relief_rows]
    assert relief_x[0] == 20.0 and relief_x[-1] == 280.0
    assert relief_y[0] == 180.0 and relief_y[-1] == 20.0
    pitch = 260.0 / 200
    assert axes.xs[1] == pytest.approx(20.0 - pitch)
    assert np.all(np.diff(axes.xs) > 0) and np.all(np.diff(axes.ys) < 0)


def test_thin_border_transition_is_half_the_border():
    axes = build_axes(100.0, 100.0, 11, 11, border_width_mm=1.0)  # pitch 9.8 > border
    assert axes.xs[1] == pytest.approx(0.5)


def test_axes_reject_impossible_requests():
    with pytest.raises(ParameterError):
        build_axes(10.0, 10.0, 1, 5)
    with pytest.raises(ParameterError):
        build_axes(-1.0, 10.0, 5, 5)
    with pytest.raises(ParameterError):
        build_axes(10.0, 10.0, 5, 5, border_width_mm=5.0)


# ----------------------------------------------------------------------------- height mapping


def test_positive_mapping():
    mapping = height_mapping(ReliefParameters(mode=GeometryMode.POSITIVE, relief_height_mm=10.0,
                                              base_thickness_mm=5.0, background_elevation_mm=2.0))
    assert mapping.z_at_zero_mm == 7.0 and mapping.z_at_one_mm == 17.0
    assert mapping.total_thickness_mm == 17.0
    assert mapping.reference_surface_z_mm is None
    assert np.array_equal(mapping.to_z(np.array([0.0, 0.5, 1.0], np.float32)), [7.0, 12.0, 17.0])


def test_solid_mapping_puts_the_highest_point_on_the_block_face():
    mapping = height_mapping(ReliefParameters(mode=GeometryMode.SOLID, total_thickness_mm=36.0,
                                              relief_height_mm=12.0))
    assert mapping.z_at_zero_mm == 24.0 and mapping.z_at_one_mm == 36.0
    assert mapping.total_thickness_mm == 36.0 and mapping.reference_surface_z_mm == 36.0


def test_negative_mapping_is_inverted_below_the_reference_surface():
    mapping = height_mapping(ReliefParameters(mode=GeometryMode.NEGATIVE, total_thickness_mm=36.0,
                                              max_cut_depth_mm=10.0, background_depth_mm=2.0))
    assert mapping.z_at_zero_mm == 34.0, "background sits 2 mm below the reference surface"
    assert mapping.z_at_one_mm == 26.0, "the highest image value is the deepest cut"
    assert mapping.span_mm == -8.0
    assert mapping.lowest_z_mm == 26.0


@pytest.mark.parametrize(
    ("level", "custom", "expected"),
    [(BorderLevel.TOP, None, 15.0), (BorderLevel.BACKGROUND, None, 5.0), (BorderLevel.CUSTOM, 9.0, 9.0)],
)
def test_border_level(level, custom, expected):
    mapping = height_mapping(ReliefParameters(mode=GeometryMode.POSITIVE, border_width_mm=10.0,
                                              border_level=level, border_custom_z_mm=custom))
    assert mapping.border_z_mm == expected


def test_custom_border_cannot_rise_above_a_block():
    with pytest.raises(ParameterError, match="above the block face"):
        height_mapping(ReliefParameters(mode=GeometryMode.SOLID, border_width_mm=10.0,
                                        border_level=BorderLevel.CUSTOM, border_custom_z_mm=40.0))
