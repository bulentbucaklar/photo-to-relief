"""Tone transformations and resampling."""

from __future__ import annotations

import numpy as np
import pytest

from photo_to_relief.core.configuration.parameters import HeightAdjustments
from photo_to_relief.core.errors import ParameterError
from photo_to_relief.heightmap import transformations as tf
from photo_to_relief.heightmap.resampling import resample_align_corners, smooth_gaussian


def sample() -> np.ndarray:
    data = np.linspace(0.0, 1.0, 35, dtype=np.float32).reshape(5, 7)
    data.setflags(write=False)
    return data


def test_transformations_never_modify_their_input():
    data = sample()
    original = data.copy()
    tf.invert(data)
    tf.apply_levels(data, 0.1, 0.9, 2.0, 0.2, 0.8)
    tf.apply_gamma(data, 0.5)
    tf.clip(data, 0.2, 0.7)
    tf.normalize(data)
    assert np.array_equal(data, original)


def test_invert_twice_is_identity_for_exact_values():
    data = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    assert np.array_equal(tf.invert(tf.invert(data)), data)
    assert np.array_equal(tf.invert(data), np.array([[1.0, 0.75], [0.5, 0.0]], dtype=np.float32))


def test_levels_identity_and_stretch():
    data = sample()
    assert np.array_equal(tf.apply_levels(data), data)
    stretched = tf.apply_levels(data, in_black=0.25, in_white=0.75)
    assert stretched.min() == 0.0 and stretched.max() == 1.0
    squeezed = tf.apply_levels(data, out_black=0.2, out_white=0.6)
    assert squeezed.min() == pytest.approx(0.2) and squeezed.max() == pytest.approx(0.6)


def test_gamma_keeps_end_points_and_moves_midtones():
    data = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
    lifted = tf.apply_gamma(data, 2.0)
    assert lifted[0, 0] == 0.0 and lifted[1, 1] == 1.0
    assert lifted[0, 1] == pytest.approx(0.5)
    assert np.array_equal(tf.apply_gamma(data, 1.0), data)


def test_normalize_and_clip():
    data = np.array([[0.2, 0.4], [0.6, 0.8]], dtype=np.float32)
    assert tf.normalize(data).min() == 0.0 and tf.normalize(data).max() == 1.0
    assert np.array_equal(tf.normalize(np.full((2, 2), 0.3, dtype=np.float32)), np.zeros((2, 2), np.float32))
    assert tf.clip(data, 0.3, 0.7).min() == pytest.approx(0.3)


def test_invalid_arguments_are_rejected():
    data = sample()
    with pytest.raises(ParameterError):
        tf.apply_levels(data, in_black=0.8, in_white=0.2)
    with pytest.raises(ParameterError):
        tf.apply_gamma(data, 0.0)
    with pytest.raises(ParameterError):
        tf.clip(data, 0.9, 0.1)
    with pytest.raises(ParameterError):
        tf.apply_adjustments(data, HeightAdjustments(gamma=-1.0))


def test_identity_adjustments_return_the_same_array():
    data = sample()
    assert tf.apply_adjustments(data, HeightAdjustments()) is data


def test_adjustment_order_is_levels_then_invert():
    data = np.array([[0.0, 0.5], [0.5, 1.0]], dtype=np.float32)
    result = tf.apply_adjustments(data, HeightAdjustments(invert=True, out_white=0.5))
    assert np.allclose(result, [[1.0, 0.75], [0.75, 0.5]])


# ----------------------------------------------------------------------------- resampling


def test_same_shape_returns_the_same_array():
    data = sample()
    assert resample_align_corners(data, 5, 7) is data


def test_corner_samples_are_preserved_exactly():
    rng = np.random.default_rng(1)
    data = rng.random((9, 13), dtype=np.float32)
    up = resample_align_corners(data, 33, 49)
    assert up.shape == (33, 49) and up.dtype == np.float32
    for row, col in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert up[row, col] == data[row, col]


def test_upsampling_a_plane_stays_a_plane():
    cols, rows = np.meshgrid(np.arange(8), np.arange(6))
    plane = (0.1 + 0.05 * cols + 0.02 * rows).astype(np.float32)
    up = resample_align_corners(plane, 26, 36)
    cols_up, rows_up = np.meshgrid(np.linspace(0, 7, 36), np.linspace(0, 5, 26))
    assert np.allclose(up, 0.1 + 0.05 * cols_up + 0.02 * rows_up, atol=1e-6)


def test_integer_upsampling_keeps_source_samples():
    data = np.random.default_rng(2).random((5, 6), dtype=np.float32)
    up = resample_align_corners(data, 9, 11)  # exactly one new sample between neighbours
    assert np.array_equal(up[::2, ::2], data)


def test_downsampling_keeps_constants_and_range():
    constant = np.full((64, 80), 0.37, dtype=np.float32)
    assert np.allclose(resample_align_corners(constant, 16, 20), 0.37, atol=1e-7)
    noisy = np.random.default_rng(4).random((64, 80), dtype=np.float32)
    down = resample_align_corners(noisy, 16, 20)
    assert down.min() >= 0.0 and down.max() <= 1.0
    assert down.std() < noisy.std(), "anti-aliasing must average fine detail"


def test_resample_rejects_degenerate_targets():
    with pytest.raises(ParameterError):
        resample_align_corners(sample(), 1, 7)
    with pytest.raises(ParameterError):
        resample_align_corners(np.zeros(5, dtype=np.float32), 2, 2)


def test_smoothing_zero_is_identity_and_positive_reduces_roughness():
    data = np.random.default_rng(5).random((40, 40), dtype=np.float32)
    assert smooth_gaussian(data, 0.0, 0.0) is data
    smooth = smooth_gaussian(data, 2.0, 2.0)
    assert smooth.std() < data.std()
    assert np.allclose(smooth_gaussian(np.full((8, 8), 0.5, np.float32), 3.0, 3.0), 0.5)
    with pytest.raises(ParameterError):
        smooth_gaussian(data, -1.0, 0.0)
