"""Tool reachability: the surface a round tool can actually cut, against known shapes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from photo_to_relief.cnc.material_profiles import ToolType
from photo_to_relief.cnc.tool_reach import analyse_tool_reach
from photo_to_relief.core.errors import ParameterError

PITCH = 0.1


def surface(profile: np.ndarray, rows: int = 61) -> np.ndarray:
    """Extrude a cross-section along Y."""
    return np.tile(profile, (rows, 1))


def x_axis(half_width: float) -> np.ndarray:
    return np.arange(-half_width, half_width + PITCH / 2, PITCH)


def test_a_flat_surface_is_fully_reachable():
    report = analyse_tool_reach(np.full((40, 50), 12.0), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    assert report.max_uncut_mm == 0.0
    assert report.uncut_fraction == 0.0
    assert report.reachable


def test_ball_nose_in_a_v_groove_leaves_the_predicted_material():
    """A ball of radius R resting in a 90 degree V leaves R (sqrt 2 - 1) at the apex."""
    x = x_axis(8.0)
    z = 10.0 - np.clip(4.0 - np.abs(x), 0.0, None)  # 4 mm deep, 45 degree walls
    report = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    expected = 1.5 * (math.sqrt(2.0) - 1.0)
    assert report.max_uncut_mm == pytest.approx(expected, abs=0.03)
    assert not report.reachable
    assert 0.0 < report.uncut_fraction < 0.2
    # The residual sits at the bottom of the groove, nowhere else.
    middle = report.uncut_mm[30]
    assert int(np.argmax(middle)) == len(x) // 2
    assert middle[0] == 0.0 and middle[-1] == 0.0


def test_a_round_groove_wider_than_the_tool_is_fully_cut():
    """A shallow arc of radius 4 mm is gentler than a 1.5 mm ball everywhere."""
    x = x_axis(8.0)
    groove_radius, depth = 4.0, 1.5
    z = 10.0 - np.clip(np.sqrt(np.clip(groove_radius**2 - x**2, 0.0, None)) - (groove_radius - depth), 0.0, None)
    report = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    assert z.min() == pytest.approx(10.0 - depth)
    assert report.max_uncut_mm < 0.02
    assert report.reachable


def test_a_round_groove_narrower_than_the_tool_is_not():
    x = x_axis(6.0)
    groove_radius = 1.0
    inside = np.abs(x) < groove_radius
    z = np.full_like(x, 10.0)
    z[inside] = 10.0 - np.sqrt(groove_radius**2 - x[inside] ** 2)
    report = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    # A 1.5 mm ball over a 2 mm wide slot dips 1.5 - sqrt(1.5^2 - 1^2) = 0.382 mm; the slot is 1 mm deep.
    assert report.max_uncut_mm == pytest.approx(1.0 - (1.5 - math.sqrt(1.5**2 - 1.0)), abs=0.03)


def test_flat_end_mill_cannot_enter_a_slot_narrower_than_itself():
    x = x_axis(6.0)
    z = np.where(np.abs(x) < 1.0, 7.0, 10.0)  # 2 mm slot, 3 mm deep
    narrow = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.FLAT_END)
    assert narrow.max_uncut_mm == pytest.approx(3.0, abs=1e-9)
    wide = analyse_tool_reach(surface(z), PITCH, PITCH, 1.5, ToolType.FLAT_END)
    assert wide.max_uncut_mm == pytest.approx(0.0, abs=1e-9)


def test_convex_shapes_are_always_reachable():
    x = x_axis(3.0)
    z = np.sqrt(4.0**2 - x**2)  # a dome with nothing concave anywhere
    exact = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    assert exact.analysed_pitch_mm == PITCH
    assert exact.max_uncut_mm < 1e-9
    # A larger tool is analysed on a coarser grid; the result stays within the tolerance.
    reduced = analyse_tool_reach(surface(z), PITCH, PITCH, 6.0, ToolType.BALL_NOSE)
    assert reduced.analysed_pitch_mm > PITCH and reduced.reachable


def test_a_ball_leaves_a_fillet_at_the_foot_of_a_wall():
    """Next to a wall taller than the ball radius the ball leaves a quarter-circle fillet."""
    x = x_axis(8.0)
    z = np.where(x <= 0.0, 13.0, 10.0)  # wall face at x = 0, floor to the right
    report = analyse_tool_reach(surface(z), PITCH, PITCH, 3.0, ToolType.BALL_NOSE)
    row = report.uncut_mm[30]
    first_floor = int(np.argmax(x > 0.0))
    radius = 1.5

    def fillet(distance: float) -> float:
        return radius - math.sqrt(radius**2 - (radius - distance) ** 2)

    assert row[first_floor] == pytest.approx(fillet(PITCH), abs=0.03)
    assert row[first_floor + 5] == pytest.approx(fillet(6 * PITCH), abs=0.03)
    assert row[first_floor + 20] == 0.0, "beyond one tool radius the floor is fully cut"
    assert np.all(row[:first_floor] == 0.0), "the top of the wall is convex"


def test_large_grids_are_analysed_at_a_coarser_pitch_and_say_so():
    z = np.zeros((300, 300))
    z[:, 140:160] = -3.0  # 0.4 mm wide slot at 0.02 mm pitch
    report = analyse_tool_reach(z, 0.02, 0.02, 3.0, ToolType.BALL_NOSE)
    assert report.analysed_pitch_mm > 0.02
    assert report.max_uncut_mm > 2.0, "a slot far narrower than the tool must still be found"


def test_the_input_is_not_modified_and_bad_arguments_are_rejected():
    z = np.random.default_rng(1).random((30, 30))
    copy = z.copy()
    analyse_tool_reach(z, PITCH, PITCH, 2.0, ToolType.BALL_NOSE)
    assert np.array_equal(z, copy)
    with pytest.raises(ParameterError):
        analyse_tool_reach(z, PITCH, PITCH, 0.0, ToolType.BALL_NOSE)
    with pytest.raises(ParameterError):
        analyse_tool_reach(z, -1.0, PITCH, 2.0, ToolType.BALL_NOSE)
    with pytest.raises(ParameterError):
        analyse_tool_reach(np.zeros(5), PITCH, PITCH, 2.0, ToolType.BALL_NOSE)
