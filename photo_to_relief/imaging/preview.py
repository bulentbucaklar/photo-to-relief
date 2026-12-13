"""Pictures for visual checking of a generated surface."""

from __future__ import annotations

import math

import cv2
import numpy as np

#: Longest side of a diagnostic picture, in pixels.
DIAGNOSTIC_SIDE = 1600


def fit_picture(picture: np.ndarray, side: int = DIAGNOSTIC_SIDE) -> np.ndarray:
    """Shrink a picture so its longest side is at most ``side`` (never enlarges)."""
    rows, cols = picture.shape[:2]
    factor = side / max(rows, cols)
    if factor >= 1.0:
        return picture
    return cv2.resize(picture, (max(int(cols * factor), 1), max(int(rows * factor), 1)), interpolation=cv2.INTER_AREA)


def shaded_picture(normalized: np.ndarray, relief_height_mm: float, pitch_mm: float) -> np.ndarray:
    """The generated surface lit from the upper left, at true proportions (no exaggeration).

    Rendered from the height map itself, so it shows what will be machined: a flat
    field is one flat tone, and any ripple in the surface would be visible.
    """
    rows, cols = normalized.shape
    factor = max(1, math.ceil(max(rows, cols) / DIAGNOSTIC_SIDE))
    surface = normalized
    if factor > 1:
        surface = cv2.resize(normalized, (cols // factor, rows // factor), interpolation=cv2.INTER_AREA)
    slope_y, slope_x = np.gradient(surface.astype(np.float64) * relief_height_mm, pitch_mm * factor)
    light = np.array([-0.5, -0.6, 0.62])
    light /= np.linalg.norm(light)
    facing = (-slope_x * light[0] - slope_y * light[1] + light[2]) / np.sqrt(slope_x**2 + slope_y**2 + 1.0)
    tone = np.clip(0.15 + 0.85 * np.clip(facing, 0.0, 1.0), 0.0, 1.0)
    return cv2.cvtColor((tone * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
