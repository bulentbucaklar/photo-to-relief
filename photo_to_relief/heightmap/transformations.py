"""Tone transformations of normalized height arrays.

Every function is pure: it takes heights in ``[0, 1]`` and returns a new ``float32``
array. Inputs are never modified, which keeps processing non-destructive.
"""

from __future__ import annotations

import numpy as np

from photo_to_relief.core.configuration.parameters import HeightAdjustments
from photo_to_relief.core.errors import ParameterError


def _as_float64(heights: np.ndarray) -> np.ndarray:
    return np.asarray(heights, dtype=np.float64)


def invert(heights: np.ndarray) -> np.ndarray:
    """Return ``1 - h``."""
    return (1.0 - _as_float64(heights)).astype(np.float32)


def clip(heights: np.ndarray, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    """Limit heights to ``[low, high]``."""
    if not low <= high:
        raise ParameterError(f"clip: low ({low}) must not exceed high ({high}).")
    return np.clip(_as_float64(heights), low, high).astype(np.float32)


def apply_gamma(heights: np.ndarray, gamma: float) -> np.ndarray:
    """Return ``h ** (1 / gamma)``. Gamma above 1 lifts mid-tones, below 1 lowers them."""
    if not gamma > 0.0:
        raise ParameterError(f"gamma must be positive (got {gamma}).")
    if gamma == 1.0:
        return np.array(heights, dtype=np.float32, copy=True)
    base = np.clip(_as_float64(heights), 0.0, 1.0)
    return np.power(base, 1.0 / gamma).astype(np.float32)


def apply_levels(
    heights: np.ndarray,
    in_black: float = 0.0,
    in_white: float = 1.0,
    gamma: float = 1.0,
    out_black: float = 0.0,
    out_white: float = 1.0,
) -> np.ndarray:
    """Levels adjustment: stretch ``in_black..in_white`` to 0..1, gamma, map to output range."""
    if not in_black < in_white:
        raise ParameterError("levels: in_black must be lower than in_white.")
    if not gamma > 0.0:
        raise ParameterError(f"levels: gamma must be positive (got {gamma}).")
    values = (_as_float64(heights) - in_black) / (in_white - in_black)
    np.clip(values, 0.0, 1.0, out=values)
    if gamma != 1.0:
        np.power(values, 1.0 / gamma, out=values)
    values *= out_white - out_black
    values += out_black
    return values.astype(np.float32)


def normalize(heights: np.ndarray) -> np.ndarray:
    """Stretch the occupied range to exactly 0..1. A constant input becomes all zeros."""
    values = _as_float64(heights)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.float32)
    return ((values - low) / (high - low)).astype(np.float32)


def apply_adjustments(heights: np.ndarray, adjustments: HeightAdjustments) -> np.ndarray:
    """Apply :class:`HeightAdjustments` in its documented order.

    Identity adjustments return the input array unchanged (same object, no copy), so
    untouched data stays bit-exact.
    """
    if adjustments.is_identity:
        return heights
    problems = adjustments.problems()
    if problems:
        raise ParameterError("Invalid height adjustments:\n- " + "\n- ".join(problems))
    result = heights
    if (
        adjustments.in_black != 0.0
        or adjustments.in_white != 1.0
        or adjustments.gamma != 1.0
        or adjustments.out_black != 0.0
        or adjustments.out_white != 1.0
    ):
        result = apply_levels(
            result,
            adjustments.in_black,
            adjustments.in_white,
            adjustments.gamma,
            adjustments.out_black,
            adjustments.out_white,
        )
    if adjustments.invert:
        result = invert(result)
    return result
