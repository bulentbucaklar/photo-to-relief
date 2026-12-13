"""Photograph -> relief: rectification, shading detail, clean edges, tool reach."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from photo_scenes import LIGHT, BlurredTruth, GridRipple, relief_scene, shade

from photo_to_relief.ai.depth_estimation import estimate_shift_averaged
from photo_to_relief.core.errors import ParameterError
from photo_to_relief.photo.finishing import panel_geometry
from photo_to_relief.photo.parameters import (
    PanelShape,
    PhotoRegion,
    PhotoReliefParameters,
    ShapeSource,
)
from photo_to_relief.photo.pipeline import photo_relief
from photo_to_relief.photo.rectify import fill_masks, rectify_panel
from photo_to_relief.photo.shading import (
    clean_surface,
    equalize_contrast,
    flow_smooth,
    remove_trend,
    shading_detail,
    shading_relief,
)


def _band(values: np.ndarray, low: float, high: float) -> np.ndarray:
    values = values.astype(np.float64)
    return cv2.GaussianBlur(values, (0, 0), low) - cv2.GaussianBlur(values, (0, 0), high)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


# ------------------------------------------------------------------ rectification
def test_rectification_undoes_perspective():
    y, x = np.mgrid[0:300, 0:200]
    pattern = np.dstack([(127 + 100 * np.sin(x / 9.0) * np.cos(y / 13.0))] * 3).astype(np.uint8)
    corners = np.array([(60, 40), (300, 70), (290, 420), (50, 380)], dtype=np.float32)
    flat = np.array([(0, 0), (199, 0), (199, 299), (0, 299)], dtype=np.float32)
    photo = cv2.warpPerspective(pattern, cv2.getPerspectiveTransform(flat, corners), (360, 460),
                                flags=cv2.INTER_CUBIC, borderValue=(255, 0, 0))
    region = PhotoRegion(corners=tuple(map(tuple, corners.tolist())))
    panel = rectify_panel(photo, region, aspect=200 / 300)
    assert abs(panel.shape[1] / panel.shape[0] - 200 / 300) < 0.01
    back = cv2.resize(panel, (200, 300), interpolation=cv2.INTER_AREA).astype(np.float64)
    assert np.abs(back[10:-10, 10:-10] - pattern[10:-10, 10:-10]).mean() < 6.0


def test_inset_keeps_the_frame_out():
    photo = np.full((200, 200, 3), 255, np.uint8)
    photo[50:150, 50:150] = 40  # dark panel on a white wall
    plain = rectify_panel(photo, PhotoRegion(corners=((48, 48), (152, 48), (152, 152), (48, 152))), aspect=1.0)
    inset = rectify_panel(photo, PhotoRegion(corners=((48, 48), (152, 48), (152, 152), (48, 152)), inset=0.04), aspect=1.0)
    assert plain.max() > 200, "without inset the wall shows at the border"
    assert inset.max() < 80


def test_ellipse_region_is_sampled_to_its_bounding_box():
    photo = np.zeros((300, 400, 3), np.uint8)
    cv2.ellipse(photo, (200, 150), (120, 80), 0, 0, 360, (200, 200, 200), -1)
    panel = rectify_panel(photo, PhotoRegion(ellipse=(200, 150, 120, 80)), aspect=1.0)
    rows, cols = panel.shape[:2]
    assert rows == cols == 240
    assert panel[rows // 2, cols // 2, 0] > 150 and panel[rows // 2, 3, 0] > 150 and panel[2, 2, 0] < 50


def test_masked_objects_are_filled_from_their_surroundings():
    photo = np.full((120, 160, 3), 180, np.uint8)
    photo[40:70, 50:90] = 0  # a lamp in front of the panel
    cleaned = fill_masks(photo, (((46, 36), (94, 36), (94, 74), (46, 74)),))
    assert cleaned[55, 70].min() > 170 and np.array_equal(cleaned[5, 5], photo[5, 5])


def test_a_large_masked_area_is_filled_all_the_way_in():
    """A hole far wider than the fill's blur must not stay dark in the middle."""
    y, x = np.mgrid[0:600, 0:800]
    photo = np.dstack([150 + 50 * x / 800] * 3).astype(np.uint8)  # a gentle left-to-right ramp
    photo[100:500, 200:700] = 0
    cleaned = fill_masks(photo, (((190, 90), (710, 90), (710, 510), (190, 510)),))
    inside = cleaned[100:500, 200:700, 0].astype(int)
    assert inside.min() >= 150 and inside.max() <= 200
    assert inside[:, -20:].mean() > inside[:, :20].mean(), "the fill follows the surroundings"
    assert np.array_equal(cleaned[:80, :], photo[:80, :]), "outside the masks nothing changes"


def test_a_mask_touching_the_picture_edge_is_filled():
    photo = np.full((300, 400, 3), 170, np.uint8)
    photo[:120, 250:] = 20  # background showing through a broken corner
    cleaned = fill_masks(photo, (((240, 0), (400, 0), (400, 130), (240, 130)),))
    assert cleaned[:120, 250:].min() > 150


def test_region_needs_exactly_one_outline():
    with pytest.raises(ParameterError):
        PhotoRegion().validate()
    with pytest.raises(ParameterError):
        PhotoRegion(corners=((0, 0), (1, 0), (1, 1)), ellipse=None).validate()


# ------------------------------------------------------------------ panel outline
def test_panel_geometry_measures_distance_to_the_outline():
    rect = panel_geometry(PanelShape.RECTANGLE, 200.0, 300.0, 301, 201)
    assert rect.inside.all() and abs(rect.edge_distance_mm[150, 100] - 100.0) < 1e-6
    assert rect.edge_distance_mm[0, 50] == 0.0

    disc = panel_geometry(PanelShape.ROUND, 200.0, 200.0, 201, 201)
    assert disc.inside[100, 100] and not disc.inside[2, 2]
    assert abs(disc.edge_distance_mm[100, 100] - 100.0) < 1e-6 and abs(disc.edge_distance_mm[100, 10] - 10.0) < 0.5

    arch = panel_geometry(PanelShape.ARCH, 200.0, 300.0, 301, 201)
    assert arch.niche_distance_mm[5, 5] < 0.0, "the corners above the arch are outside the niche"
    assert arch.niche_distance_mm[5, 100] > 0.0 and arch.niche_distance_mm[250, 3] > 0.0
    assert abs(arch.niche_distance_mm[100, 100] - 100.0) < 1e-6


# ------------------------------------------------------------------ depth clean-up
def test_plane_removal_levels_a_tilted_background():
    y, x = np.mgrid[0:200, 0:160].astype(np.float64)
    bump = 5.0 * np.exp(-((x - 80) ** 2 + (y - 70) ** 2) / (2 * 20.0**2))
    levelled = remove_trend(bump + 0.03 * x - 0.02 * y + 3.0, np.ones(bump.shape, bool), order=1)
    background = np.hypot(x - 80, y - 70) > 70
    assert np.ptp(levelled[background]) < 0.15
    assert abs((levelled.max() - np.median(levelled[background])) - 5.0) < 0.2


def test_shift_averaging_removes_the_patch_grid_ripple():
    _, picture = relief_scene(280, 280)
    clean = GridRipple.clean(picture)
    single = GridRipple().estimate(picture, short_side=280)
    averaged = estimate_shift_averaged(GridRipple(), picture, short_side=280)
    inner = (slice(20, -20), slice(20, -20))
    assert np.std((averaged - clean)[inner]) < 0.25 * np.std((single - clean)[inner])


# ------------------------------------------------------------------ detail from shading
def test_shading_finds_the_light_and_the_fine_detail():
    height, picture = relief_scene()
    coarse = cv2.GaussianBlur(height, (0, 0), 7.0)
    gray = picture[..., 0].astype(np.float32) / 255.0
    detail = shading_detail(gray, coarse / coarse.max(), np.ones(gray.shape, bool), crossover_px=5.0)
    true_direction = np.array(LIGHT) / np.linalg.norm(LIGHT)
    assert float(np.dot(detail.light, true_direction)) > np.cos(np.radians(20.0))
    assert detail.gain > 0.0 and detail.correlation > 0.3
    fine_truth = _band(height, 1.0, 5.0)
    window = (slice(150, 260), slice(100, 200))
    assert _correlation(detail.detail[window], fine_truth[window]) > 0.6
    merged = coarse / coarse.max() + detail.detail
    assert (_correlation(_band(merged, 1.0, 5.0)[window], fine_truth[window])
            > _correlation(_band(coarse, 1.0, 5.0)[window], fine_truth[window]) + 0.3)


def test_a_flat_noisy_picture_gives_no_detail():
    rng = np.random.default_rng(7)
    height, _ = relief_scene(fine=False)
    coarse = cv2.GaussianBlur(height, (0, 0), 7.0)
    gray = np.clip(0.6 + rng.normal(0.0, 0.03, height.shape), 0, 1).astype(np.float32)
    detail = shading_detail(gray, coarse / coarse.max(), np.ones(gray.shape, bool), crossover_px=5.0)
    assert np.abs(detail.detail).max() < 0.02, "noise must not become relief"


# ------------------------------------------------------------------ whole pipeline
def _params(**changes) -> PhotoReliefParameters:
    base = dict(width_mm=240.0, height_mm=320.0, relief_depth_mm=20.0, tool_diameter_mm=6.0,
                edge_land_mm=5.0, edge_blend_mm=25.0, edge_band_mm=80.0)
    base.update(changes)
    return PhotoReliefParameters(**base)


WHOLE = PhotoRegion(corners=((0, 0), (239, 0), (239, 319), (0, 319)))


def test_photo_relief_is_a_clean_machinable_surface():
    height, picture = relief_scene()
    # Heights as estimated (no equalization, tilt removed only): the result must follow the estimate.
    result = photo_relief(picture, WHOLE, _params(local_contrast=0.0, ground_order=1), BlurredTruth(height, tilt=6.0))
    data = result.heightfield.data
    rows, cols = data.shape
    assert 0.74 < result.output_pitch_mm <= 0.75, "pitch must let the tool check run (radius / 4)"
    assert cols == math.ceil(240 / 0.75) + 1 and rows == math.ceil(320 / 0.75) + 1
    assert data.dtype == np.float32 and data.max() == 1.0 and data.min() >= 0.0
    assert 15.0 < result.relief_height_mm <= 20.0 + 1e-6
    assert result.tool_reach.reachable and result.tool_reach.max_uncut_mm <= 0.1

    z = data.astype(np.float64) * result.relief_height_mm
    land = np.ones(data.shape, bool)
    edge = int(4.0 / result.output_pitch_mm)
    land[edge:-edge, edge:-edge] = False
    assert np.ptp(z[land]) < 0.05, "the outline must end flat (frameless clean edge)"

    truth = cv2.resize(height, (cols, rows), interpolation=cv2.INTER_CUBIC)
    margin = int(45.0 / result.output_pitch_mm)
    inner = (slice(margin, -margin), slice(margin, -margin))
    assert _correlation(z[inner], truth[inner]) > 0.9, "overall shape comes from the depth estimate"


def test_detail_strength_controls_what_shading_adds():
    height, picture = relief_scene()
    with_detail = photo_relief(picture, WHOLE, _params(), BlurredTruth(height))
    without = photo_relief(picture, WHOLE, _params(detail_strength=0.0), BlurredTruth(height))
    rows, cols = with_detail.heightfield.data.shape
    truth = _band(cv2.resize(height, (cols, rows), interpolation=cv2.INTER_CUBIC), 1.5, 7.0)
    window = (slice(int(rows * 0.5), int(rows * 0.8)), slice(int(cols * 0.42), int(cols * 0.8)))
    fine_with = _band(with_detail.heightfield.data, 1.5, 7.0)[window]
    fine_without = _band(without.heightfield.data, 1.5, 7.0)[window]
    assert _correlation(fine_with, truth[window]) > 0.5
    assert np.std(fine_with) > 2.0 * np.std(fine_without)
    assert with_detail.detail_gain > 0.0 and without.detail_gain == 0.0


def test_photo_relief_is_reproducible():
    height, picture = relief_scene()
    first = photo_relief(picture, WHOLE, _params(), BlurredTruth(height))
    second = photo_relief(picture, WHOLE, _params(), BlurredTruth(height))
    assert np.array_equal(first.heightfield.data, second.heightfield.data)
    assert first.relief_height_mm == second.relief_height_mm


def test_round_panel_is_filled_at_rim_level_outside_the_disc():
    height, _ = relief_scene(320, 320)
    picture = shade(height)
    region = PhotoRegion(ellipse=(160.0, 160.0, 150.0, 150.0))
    result = photo_relief(picture, region, _params(width_mm=200.0, height_mm=200.0, shape=PanelShape.ROUND),
                          BlurredTruth(height))
    data = result.heightfield.data
    geometry = panel_geometry(PanelShape.ROUND, 200.0, 200.0, *data.shape)
    outside = data[~geometry.inside]
    rim = data[geometry.inside & (geometry.edge_distance_mm < 3.0)]
    assert np.ptp(outside) < 1e-6 and abs(float(outside[0]) - float(np.median(rim))) < 0.01
    assert result.tool_reach.reachable


def test_arch_panel_keeps_the_stock_face_above_the_arch():
    height, picture = relief_scene()
    result = photo_relief(picture, WHOLE, _params(shape=PanelShape.ARCH), BlurredTruth(height))
    data = result.heightfield.data
    rows, cols = data.shape
    assert data[2, 2] == 1.0 and data[2, cols - 3] == 1.0, "corners above the arch stay on the stock face"
    assert data[rows // 2, cols // 2] < 0.95, "the niche is recessed"
    assert result.tool_reach.reachable


def test_parameters_are_checked_before_any_work():
    height, picture = relief_scene()
    estimator = BlurredTruth(height)
    with pytest.raises(ParameterError, match="relief_depth_mm"):
        photo_relief(picture, WHOLE, _params(relief_depth_mm=0.0), estimator)
    with pytest.raises(ParameterError, match="outside the picture"):
        photo_relief(picture, PhotoRegion(corners=((0, 0), (900, 0), (900, 319), (0, 319))), _params(), estimator)
    assert estimator.calls == 0


# ------------------------------------------------------------------ flat panels: trend and contrast
def test_trend_removal_levels_a_bowl_under_waves():
    y, x = np.mgrid[0:240, 0:200].astype(np.float64)
    waves = np.sin(2 * np.pi * (x + 0.4 * y) / 30.0)
    bowl = 25.0 * (((x - 100) / 100) ** 2 + ((y - 120) / 120) ** 2)
    levelled = remove_trend(waves + bowl + 0.05 * x, np.ones(waves.shape, bool), order=4)
    crests = cv2.dilate(levelled, np.ones((41, 41), np.uint8))[30:-30, 30:-30]
    floors = cv2.erode(levelled, np.ones((41, 41), np.uint8))[30:-30, 30:-30]
    assert np.ptp(floors) < 0.8 and np.ptp(crests) < 0.8, "the waves must stand on level ground"
    assert 1.6 < float(np.median(crests - floors)) < 2.3, "and keep their own height (2.0)"


def test_trend_removal_keeps_an_object_standing_on_the_ground():
    y, x = np.mgrid[0:200, 0:160].astype(np.float64)
    bump = 5.0 * np.exp(-((x - 80) ** 2 + (y - 70) ** 2) / (2 * 20.0**2))
    levelled = remove_trend(bump + 0.03 * x - 0.02 * y + 3.0, np.ones(bump.shape, bool), order=4)
    background = np.hypot(x - 80, y - 70) > 70
    assert np.ptp(levelled[background]) < 0.6
    assert levelled.max() - np.median(levelled[background]) > 4.2


def test_contrast_equalisation_gives_weak_areas_their_share_of_the_depth():
    y, x = np.mgrid[0:200, 0:400].astype(np.float64)
    strength = np.where(x < 200, 1.0, 0.2)
    waves = 0.5 + 0.5 * strength * np.sin(2 * np.pi * y / 24.0)
    waves[:, 300:] = 0.5  # a plain area
    equal = equalize_contrast(waves, np.ones(waves.shape, bool), window_px=48.0, floor=0.25)
    assert equal.min() >= 0.0 and equal.max() <= 1.0
    strong, weak, plain = np.ptp(equal[40:160, 40:160]), np.ptp(equal[40:160, 225:275]), np.ptp(equal[40:160, 372:396])
    assert weak > 0.4 * strong, "weak relief must be lifted towards the strong one"
    assert plain < 0.05 * strong, "a plain area must stay plain (no noise amplified)"


def test_shading_alone_builds_a_relief_lit_from_above():
    y, x = np.mgrid[0:300, 0:240].astype(np.float64)
    height = 4.0 * np.sin(2 * np.pi * (y + 0.3 * x) / 40.0) + 2.0 * np.sin(2 * np.pi * (x - 0.2 * y) / 55.0)
    gray = shade(height, light=(0.0, -0.8), hollows=0.25)[..., 0].astype(np.float32) / 255.0
    relief = shading_relief(gray, np.ones(gray.shape, bool), scale_px=20.0)
    inner = (slice(30, -30), slice(30, -30))
    assert _correlation(relief[inner], height[inner]) > 0.7


def test_shape_from_shading_mode_does_not_ask_the_network():
    height, picture = relief_scene()
    estimator = BlurredTruth(height)
    result = photo_relief(picture, WHOLE, _params(shape_source=ShapeSource.SHADING), estimator)
    assert estimator.calls == 0 and result.model_name == "not used"
    assert result.tool_reach.reachable and result.heightfield.data.max() == 1.0
    assert np.ptp(result.heightfield.data) > 0.5


def test_default_settings_give_the_lower_form_its_share_of_the_depth():
    height, picture = relief_scene(fine=False)  # two domes: 14 and 9 high
    plain = photo_relief(picture, WHOLE, _params(local_contrast=0.0, ground_order=1), BlurredTruth(height))
    equal = photo_relief(picture, WHOLE, _params(), BlurredTruth(height))

    def lower_dome(result) -> float:
        data = result.heightfield.data
        rows, cols = data.shape
        floor = float(np.median(data[int(rows * 0.45):int(rows * 0.55), int(cols * 0.75):int(cols * 0.85)]))
        return float(data[int(rows * 0.72), int(cols * 0.32)]) - floor

    assert lower_dome(equal) > 1.25 * lower_dome(plain)


# ------------------------------------------------------------------ clean surfaces
def test_flow_smoothing_cleans_along_the_lines_and_keeps_their_profile():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:200, 0:240].astype(np.float64)
    across = x * 0.94 + y * 0.34  # ridges run at an angle
    ridges = 0.5 + 0.4 * np.sin(2 * np.pi * across / 24.0)
    noisy = ridges + rng.normal(0.0, 0.05, ridges.shape)
    cleaned = flow_smooth(noisy, length_px=10.0)
    inner = (slice(25, -25), slice(25, -25))
    assert np.std((cleaned - ridges)[inner]) < np.std((noisy - ridges)[inner]) / 3.0
    assert np.ptp(cleaned[inner]) > 0.9 * 0.8, "the ridges must keep their height"


def test_cleaning_takes_the_grain_off_plain_areas_and_keeps_edges_crisp():
    rng = np.random.default_rng(5)
    step = np.zeros((160, 200))
    step[:, 100:] = 0.6
    step = cv2.GaussianBlur(step, (0, 0), 1.0)
    cleaned = clean_surface(step + rng.normal(0.0, 0.02, step.shape), short_side=600)
    assert np.std(cleaned[20:140, 20:80]) < 0.02 / 4.0
    profile = cleaned[80]
    rise = int(np.argmax(profile > 0.54)) - int(np.argmax(profile > 0.06))
    assert rise <= 5, "the edge must stay crisp"


def test_a_photograph_coarser_than_the_tool_radius_is_reported():
    height, picture = relief_scene()
    fine = photo_relief(picture, WHOLE, _params(), BlurredTruth(height))  # 1 mm per pixel, radius 3 mm
    coarse = photo_relief(picture, WHOLE, _params(width_mm=1200.0, height_mm=1600.0, output_pitch_mm=3.0),
                          BlurredTruth(height))  # 5 mm per pixel
    assert not any("coarse" in note for note in fine.notes)
    assert any("coarse" in note and "5.0 mm" in note for note in coarse.notes)
