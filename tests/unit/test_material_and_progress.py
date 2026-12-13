"""Material limits, data directory, progress and cancellation."""

from __future__ import annotations

import numpy as np
import pytest

from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile
from photo_to_relief.cnc.validation import check_material_limits, surface_slope
from photo_to_relief.core.errors import OperationCancelled, ParameterError
from photo_to_relief.core.progress import CancellationToken, TaskContext, null_context
from photo_to_relief.core.severity import Severity

XS = np.linspace(0.0, 20.0, 11)  # 2 mm pitch, finer than the default 3 mm tool
YS = np.linspace(16.0, 0.0, 9)


def surface(low: float, high: float) -> np.ndarray:
    z = np.full((9, 11), high)
    z[4, 5] = low
    return z


def finding_codes(report) -> dict[str, Severity]:
    return {finding.code: finding.severity for finding in report.findings}


# ----------------------------------------------------------------------------- material


def test_surface_inside_all_limits():
    report = check_material_limits(XS, YS, surface(low=20.0, high=36.0), MDF_36)
    assert report.material_limits_ok and not report.has_warnings
    assert report.required_depth_mm == pytest.approx(16.0)
    assert report.remaining_thickness_mm == pytest.approx(20.0)
    assert report.facing_allowance_mm == pytest.approx(0.0)
    assert not report.fully_evaluated, "pending analyses must be visible"
    assert "NOT FULLY EVALUATED" in "\n".join(report.summary_lines())


def test_cut_too_deep_and_too_little_material_left():
    report = check_material_limits(XS, YS, surface(low=4.0, high=36.0), MDF_36)
    found = finding_codes(report)
    assert not report.material_limits_ok
    assert found["depth_exceeds_limit"] is Severity.ERROR  # 32 mm > 30 mm
    assert found["remaining_too_thin"] is Severity.ERROR  # 4 mm < 6 mm


def test_remaining_material_inside_the_safety_margin_is_a_warning():
    report = check_material_limits(XS, YS, surface(low=6.5, high=36.0), MDF_36)
    assert report.material_limits_ok and report.has_warnings
    assert finding_codes(report)["remaining_within_margin"] is Severity.WARNING


def test_limits_are_inclusive():
    report = check_material_limits(XS, YS, surface(low=7.0, high=36.0), MDF_36)
    assert report.material_limits_ok and not report.has_warnings  # exactly min + margin
    report = check_material_limits(XS, YS, surface(low=6.0, high=36.0), MDF_36)
    assert report.material_limits_ok, "exactly the minimum is allowed"


def test_model_thicker_than_stock():
    report = check_material_limits(XS, YS, surface(low=30.0, high=40.0), MDF_36)
    assert finding_codes(report)["model_exceeds_stock"] is Severity.ERROR


def test_model_thinner_than_stock_reports_facing():
    report = check_material_limits(XS, YS, surface(low=10.0, high=18.0), MDF_36)
    assert finding_codes(report)["facing_required"] is Severity.INFO
    assert report.facing_allowance_mm == pytest.approx(18.0)
    assert report.required_depth_mm == pytest.approx(26.0)


def test_stock_thickness_is_a_setting():
    z = surface(low=12.0, high=18.0)
    assert not check_material_limits(XS, YS, z, MDF_36.with_changes(max_machining_depth_mm=20.0)).material_limits_ok
    thin = MaterialProfile(stock_thickness_mm=18.0, max_machining_depth_mm=14.0, min_remaining_thickness_mm=4.0)
    assert check_material_limits(XS, YS, z, thin).material_limits_ok


def test_coarse_mesh_relative_to_tool_is_a_warning():
    coarse_x, coarse_y = np.linspace(0.0, 100.0, 11), np.linspace(80.0, 0.0, 9)  # 10 mm pitch
    report = check_material_limits(coarse_x, coarse_y, surface(20.0, 36.0), MDF_36)
    assert finding_codes(report)["mesh_coarser_than_tool"] is Severity.WARNING
    assert "mesh_coarser_than_tool" not in finding_codes(
        check_material_limits(XS, YS, surface(20.0, 36.0), MDF_36))


def test_tool_reach_is_part_of_the_material_report():
    xs = np.arange(0.0, 30.01, 0.25)
    ys = np.arange(20.0, -0.01, -0.25)
    z = np.full((ys.size, xs.size), 36.0)
    z[:, 58:63] = 30.0  # a slot 1.25 mm wide and 6 mm deep: a 3 mm tool cannot enter
    report = check_material_limits(xs, ys, z, MDF_36)
    found = {finding.code: finding for finding in report.findings}
    assert found["tool_cannot_reach"].severity is Severity.WARNING
    assert report.tool_reach is not None and report.tool_reach.max_uncut_mm > 4.0
    assert found["tool_cannot_reach"].value_mm == pytest.approx(report.tool_reach.max_uncut_mm)
    assert report.material_limits_ok, "reach is a warning; the stock limits themselves are respected"
    assert not any("reachability" in name for name in report.not_evaluated)
    assert "cannot reach" in "\n".join(report.summary_lines())

    flat = check_material_limits(xs, ys, np.full_like(z, 36.0), MDF_36)
    assert flat.tool_reach is not None and flat.tool_reach.reachable
    assert "tool_cannot_reach" not in {finding.code for finding in flat.findings}
    assert flat.to_dict()["tool_reach"]["max_uncut_mm"] == 0.0


def test_slope_of_a_known_plane():
    z = np.tile(XS * np.tan(np.radians(30.0)), (9, 1))
    max_slope, steep = surface_slope(XS, YS, z)
    assert max_slope == pytest.approx(30.0, abs=1e-9) and steep == 0.0
    wall = np.zeros((9, 11))
    wall[:, 6:] = 100.0
    max_slope, steep = surface_slope(XS, YS, wall)
    assert max_slope > 80.0 and steep == pytest.approx(0.1)


def test_invalid_material_is_rejected():
    with pytest.raises(ParameterError, match="stock_thickness_mm"):
        MaterialProfile(stock_thickness_mm=0.0).validate()
    with pytest.raises(ParameterError, match="min_detail_mm"):
        MaterialProfile(min_detail_mm=-1.0).validate()
    assert MaterialProfile(tool_diameter_mm=6.0).effective_min_detail_mm == 6.0


# ----------------------------------------------------------------------------- data directory


def test_data_directory_can_be_relocated(monkeypatch, tmp_path):
    from photo_to_relief.core.logging_setup import DATA_DIR_VARIABLE, user_data_dir

    monkeypatch.setenv(DATA_DIR_VARIABLE, str(tmp_path / "portable"))
    assert user_data_dir() == tmp_path / "portable"
    monkeypatch.delenv(DATA_DIR_VARIABLE)
    assert user_data_dir().name == "photo-to-relief"


def test_test_runs_do_not_write_to_the_users_log():
    import os
    from pathlib import Path

    from photo_to_relief.core.logging_setup import user_data_dir

    assert "photo_to_relief_tests_" in str(user_data_dir())
    assert user_data_dir() != Path(os.environ.get("LOCALAPPDATA", "missing")) / "photo-to-relief"


# ----------------------------------------------------------------------------- progress


def test_subranges_map_to_one_continuous_fraction():
    seen: list[tuple[float, str]] = []
    ctx = TaskContext(lambda fraction, message: seen.append((fraction, message)))
    ctx.report(0.1, "a")
    inner = ctx.subrange(0.5, 1.0).subrange(0.0, 0.5)
    inner.report(0.0, "b")
    inner.report(1.0, "c")
    inner.report(7.0, "clamped")
    assert seen == [(0.1, "a"), (0.5, "b"), (0.75, "c"), (0.75, "clamped")]
    with pytest.raises(ValueError):
        ctx.subrange(0.8, 0.2)


def test_cancellation_is_shared_and_raises():
    token = CancellationToken()
    ctx = TaskContext(None, token)
    child = ctx.subrange(0.0, 0.5)
    child.check_cancelled()
    token.cancel()
    assert token.cancelled
    with pytest.raises(OperationCancelled):
        child.report(0.2, "x")
    with pytest.raises(OperationCancelled):
        ctx.check_cancelled()
    null_context().report(0.5, "never cancelled")
