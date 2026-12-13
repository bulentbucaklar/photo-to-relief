"""Synthetic photographs with known geometry, and stand-ins for the depth network."""

from __future__ import annotations

import cv2
import numpy as np

LIGHT = (-0.55, -0.65)  # towards the light, picture coordinates (x right, y down): upper left


def relief_scene(rows: int = 320, cols: int = 240, fine: bool = True, light: tuple[float, float] = LIGHT):
    """A plaster-like relief lit from one side. Returns (height in pixels, RGB picture)."""
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    coarse = (14.0 * np.exp(-((x - 0.5 * cols) ** 2 + (y - 0.4 * rows) ** 2) / (2 * (0.18 * cols) ** 2))
              + 9.0 * np.exp(-((x - 0.32 * cols) ** 2 + (y - 0.72 * rows) ** 2) / (2 * (0.12 * cols) ** 2)))
    window = np.exp(-((x - 0.62 * cols) ** 2 + (y - 0.64 * rows) ** 2) / (2 * (0.2 * cols) ** 2))
    ridges = 0.9 * np.sin(2 * np.pi * (x * 0.8 + y * 0.6) / 12.0) * window if fine else 0.0
    height = coarse + ridges
    return height, shade(height, light)


def shade(height: np.ndarray, light: tuple[float, float] = LIGHT, ambient: float = 0.12,
          hollows: float = 0.0) -> np.ndarray:
    """Direct light from ``light``; ``hollows`` adds soft room light, under which hollows are darker."""
    slope_y, slope_x = np.gradient(height)
    lx, ly, lz = np.array([light[0], light[1], 0.6]) / np.linalg.norm([light[0], light[1], 0.6])
    facing = (-slope_x * lx - slope_y * ly + lz) / np.sqrt(slope_x**2 + slope_y**2 + 1.0)
    local = height - cv2.GaussianBlur(height, (0, 0), 20.0)
    tone = np.clip(ambient + 0.8 * np.clip(facing, 0.0, 1.0) + hollows * local / max(float(np.ptp(local)), 1e-9), 0.0, 1.0)
    return np.dstack([tone * 255.0] * 3).astype(np.uint8)


class BlurredTruth:
    """Stands in for the network: the right overall shape, no fine detail, arbitrary scale."""

    name = "blurred truth"

    def __init__(self, height: np.ndarray, sigma: float = 7.0, tilt: float = 0.0) -> None:
        self.calls = 0
        smooth = cv2.GaussianBlur(height.astype(np.float64), (0, 0), sigma)
        rows, cols = height.shape
        y, x = np.mgrid[0:rows, 0:cols]
        self._depth = 2.5 * smooth + 4.0 + tilt * (x / cols + 0.5 * y / rows)

    def estimate(self, rgb: np.ndarray, short_side: int = 518) -> np.ndarray:
        self.calls += 1
        rows, cols = rgb.shape[:2]
        return cv2.resize(self._depth, (cols, rows), interpolation=cv2.INTER_CUBIC).astype(np.float32)


class GridRipple:
    """A network whose answer carries a ripple locked to its 14-pixel patch grid."""

    name = "grid ripple"

    @staticmethod
    def clean(rgb: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(rgb[..., 0].astype(np.float64), (0, 0), 6.0) / 255.0

    def estimate(self, rgb: np.ndarray, short_side: int = 518) -> np.ndarray:
        rows, cols = rgb.shape[:2]
        scale = short_side / min(rows, cols)
        y, x = np.mgrid[0:rows, 0:cols]
        ripple = 0.05 * (np.cos(2 * np.pi * x * scale / 14.0) + np.cos(2 * np.pi * y * scale / 14.0))
        return (self.clean(rgb) + ripple).astype(np.float32)
