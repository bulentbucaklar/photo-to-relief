"""Clean-up of the depth estimate, and relief read from the picture's own light and shade.

The depth network gives the overall shape but little fine detail, and on a flat wall
panel it adds a broad false bowl or dome. This module

* removes that broad trend (:func:`remove_trend`),
* reads fine detail from the shading, calibrated against the depth estimate
  (:func:`shading_detail`),
* can build a relief from shading alone, for pictures the network does not
  understand (:func:`shading_relief`),
* gives every part of the panel its share of the cut depth (:func:`equalize_contrast`).

Reading shape from shading is a heuristic: it cannot tell a painted mark or a cast
shadow from a slope. It is therefore calibrated against the depth estimate where
there is one, limited in size, and dropped when the two do not agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

#: Below this agreement between shading and depth estimate, shading adds nothing.
MIN_CORRELATION = 0.2
#: Detail from shading never exceeds this share of the full relief depth.
DETAIL_LIMIT = 0.2
#: Width of the damped wedge of directions the light does not reveal (cosine units).
WEDGE = 0.35
#: Weight of samples above the fitted ground when the trend is fitted (below: 1).
TREND_ASYMMETRY = 0.12
LIGHT_FROM_ABOVE = (0.0, -1.0)


def _blur(values: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(values, (0, 0), sigma)


def remove_trend(depth: np.ndarray, inside: np.ndarray, order: int = 4, iterations: int = 12) -> np.ndarray:
    """Subtract the smooth ground the relief stands on.

    A panel photographed at an angle is tilted (order 1), and the network bends a flat
    panel into a bowl or dome (order 4 follows that). The ground is a polynomial fitted
    mostly to the low samples, so raised parts of the relief do not pull it up.
    """
    rows, cols = depth.shape
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float64)
    x = 2.0 * x / max(cols - 1, 1) - 1.0
    y = 2.0 * y / max(rows - 1, 1) - 1.0
    powers = [(i, j) for i in range(order + 1) for j in range(order + 1 - i)]
    step = max(1, int(np.sqrt(inside.sum() / 60_000.0)))
    pick = np.zeros(inside.shape, dtype=bool)
    pick[::step, ::step] = True
    pick &= inside
    design = np.column_stack([x[pick] ** i * y[pick] ** j for i, j in powers])
    values = depth[pick].astype(np.float64)
    weights = np.ones(values.size)
    coefficients = np.zeros(len(powers))
    for _ in range(iterations):
        root = np.sqrt(weights)[:, np.newaxis]
        coefficients, *_ = np.linalg.lstsq(design * root, values * root[:, 0], rcond=None)
        residual = values - design @ coefficients
        below = residual[residual <= 0.0]
        scale = 1.4826 * float(np.median(np.abs(below))) + 1e-9 if below.size else 1e-9
        # Samples above the ground count little, and the higher they stand the less:
        # the ground is what lies under the relief, not its average.
        weights = np.where(residual > 0.0, TREND_ASYMMETRY / (1.0 + (residual / (2.0 * scale)) ** 2), 1.0)
    ground = sum(c * x**i * y**j for c, (i, j) in zip(coefficients, powers, strict=True))
    return depth.astype(np.float64) - ground


def equalize_contrast(values: np.ndarray, inside: np.ndarray, window_px: float, floor: float = 0.25) -> np.ndarray:
    """Give every neighbourhood its share of the height range (result in 0..1).

    Within each window the lowest level maps to 0 and the highest towards 1. ``floor``
    (a share of the typical local range) keeps plain areas plain: without it their
    noise would be stretched to full depth.
    """
    size = max(int(window_px) | 1, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    source = values.astype(np.float32)
    low = _blur(cv2.erode(source, kernel), size / 2.5).astype(np.float64)
    high = _blur(cv2.dilate(source, kernel), size / 2.5).astype(np.float64)
    span = np.maximum(high - low, 0.0)
    typical = float(np.percentile(span[inside], 90.0))
    if not typical > 0.0:
        return np.zeros(values.shape, dtype=np.float64)
    return np.clip((values - low) / (span + floor * typical), 0.0, 1.0)


def flow_smooth(values: np.ndarray, length_px: float, iterations: int = 2) -> np.ndarray:
    """Smooth along the lines of the relief, not across them.

    At every sample the local direction of the forms is measured (structure tensor) and
    the surface is averaged along that direction only. Ridges, folds and strands become
    clean continuous lines, while their cross-section keeps its shape. Where there is no
    clear direction (plain areas, junctions) the surface is left as it is.
    """
    surface = values.astype(np.float32)
    rows, cols = surface.shape
    grid_x, grid_y = np.meshgrid(np.arange(cols, dtype=np.float32), np.arange(rows, dtype=np.float32))
    steps = max(int(round(length_px)), 1)
    sigma = max(length_px / 2.0, 0.5)
    for _ in range(iterations):
        slope_y, slope_x = np.gradient(_blur(surface, 1.0))
        tensor_scale = max(length_px * 0.6, 1.5)
        xx, xy, yy = _blur(slope_x * slope_x, tensor_scale), _blur(slope_x * slope_y, tensor_scale), _blur(slope_y * slope_y, tensor_scale)
        angle = 0.5 * np.arctan2(2.0 * xy, xx - yy)  # direction of the steepest change
        along_x, along_y = (-np.sin(angle)).astype(np.float32), np.cos(angle).astype(np.float32)
        coherence = np.sqrt((xx - yy) ** 2 + 4.0 * xy**2) / (xx + yy + 1e-12)
        total = surface.copy()
        weight_sum = np.ones_like(surface)
        for sign in (1.0, -1.0):
            at_x, at_y = grid_x.copy(), grid_y.copy()
            heading_x, heading_y = sign * along_x, sign * along_y
            for step in range(1, steps + 1):
                at_x += heading_x
                at_y += heading_y
                next_x = cv2.remap(along_x, at_x, at_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                next_y = cv2.remap(along_y, at_x, at_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                flip = np.where(next_x * heading_x + next_y * heading_y < 0.0, -1.0, 1.0).astype(np.float32)
                heading_x, heading_y = next_x * flip, next_y * flip  # the direction has no sign: keep going forward
                weight = float(np.exp(-(step**2) / (2.0 * sigma**2)))
                total += weight * cv2.remap(surface, at_x, at_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                weight_sum += weight
        share = np.clip((coherence - 0.15) / 0.35, 0.0, 1.0).astype(np.float32)
        surface = share * (total / weight_sum) + (1.0 - share) * surface
    return surface.astype(np.float64)


def clean_surface(values: np.ndarray, short_side: int, strength: float = 1.0) -> np.ndarray:
    """Take photo grain and network ripple off the surface; keep edges and lines.

    First an edge-preserving filter flattens what is much smaller than the relief's own
    steps (grain in plain areas), then the surface is smoothed along its lines.
    ``values`` are normalized heights (0..1).
    """
    if strength <= 0.0:
        return values.astype(np.float64)
    surface = values.astype(np.float32)
    space = max(0.006 * short_side * strength, 1.5)
    for _ in range(2):
        surface = cv2.bilateralFilter(surface, 0, 0.07 * strength, space)
    return flow_smooth(surface, max(0.012 * short_side * strength, 2.0))


def _relative_brightness(gray: np.ndarray, wide_px: float) -> np.ndarray:
    """Brightness relative to its surroundings: illumination falloff and broad tone removed."""
    clean = cv2.bilateralFilter(gray.astype(np.float32), 5, 0.06, 2.0)  # photo grain off, edges kept
    return (clean / (_blur(clean, wide_px) + 0.02) - 1.0).astype(np.float64)


def _soft_mask(inside: np.ndarray, feather_px: float) -> np.ndarray:
    if inside.all():
        return np.ones(inside.shape)
    shrunk = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(np.float64)
    return np.clip(_blur(shrunk, feather_px), 0.0, 1.0)


def _integrate(ratio: np.ndarray, light: np.ndarray, pad: int) -> np.ndarray:
    """Height whose slope along the light direction explains the brightness (linear shape from shading)."""
    padded = np.pad(ratio, pad, mode="reflect")
    frequency_y = np.fft.fftfreq(padded.shape[0])[:, np.newaxis]
    frequency_x = np.fft.rfftfreq(padded.shape[1])[np.newaxis, :]
    magnitude = np.hypot(frequency_x, frequency_y)
    magnitude[0, 0] = 1.0
    cosine = (frequency_x * light[0] + frequency_y * light[1]) / magnitude
    # Directions across the light leave no shading; they are damped instead of amplified.
    transfer = 1j / (2.0 * np.pi * magnitude) * cosine / (cosine**2 + WEDGE**2)
    transfer[0, 0] = 0.0
    return np.fft.irfft2(np.fft.rfft2(padded) * transfer, s=padded.shape)[pad:-pad, pad:-pad]


@dataclass(frozen=True, eq=False)
class ShadingDetail:
    #: Fine detail to add to the normalized shape (same unit: share of the relief depth).
    detail: np.ndarray
    #: Unit vector towards the light in picture coordinates (x right, y down).
    light: np.ndarray
    #: Agreement between shading and depth estimate in the sizes both can see.
    correlation: float
    #: Scale that brings the integrated shading to the unit of the shape (0 when unused).
    gain: float

    @property
    def light_direction_text(self) -> str:
        if self.gain == 0.0:
            return "not used"
        return light_text(self.light)


def light_text(light: np.ndarray | tuple[float, float]) -> str:
    horizontal = "left" if light[0] < -0.35 else "right" if light[0] > 0.35 else ""
    vertical = "upper" if light[1] < -0.35 else "lower" if light[1] > 0.35 else ""
    return "from the " + " ".join(part for part in (vertical, horizontal) if part)


def shading_detail(gray: np.ndarray, shape: np.ndarray, inside: np.ndarray, crossover_px: float) -> ShadingDetail:
    """Detail finer than ``crossover_px`` from the picture's shading.

    ``gray`` is the luminance (0..1), ``shape`` the normalized depth estimate (0..1).
    Two cues are used: the slope facing the light is brighter (direct light), and
    hollows are darker (soft light). Both are scaled by least squares against the
    depth estimate in the sizes it resolves.
    """
    none = ShadingDetail(np.zeros(shape.shape, dtype=np.float32), np.zeros(2), 0.0, 0.0)
    soft = _soft_mask(inside, crossover_px)
    ratio = _relative_brightness(gray, 6.0 * crossover_px) * soft
    core = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(int(2 * crossover_px), 1)) > 0
    if core.sum() < 64:
        core = inside

    def band(values: np.ndarray) -> np.ndarray:
        return _blur(values, crossover_px) - _blur(values, 3.0 * crossover_px)

    shape_band = band(shape.astype(np.float64))
    target = shape_band[core]

    # Light direction: brightness against the slopes of the known shape, in the sizes both show.
    slope_y, slope_x = np.gradient(shape_band)
    solution, *_ = np.linalg.lstsq(np.column_stack((slope_x[core], slope_y[core])), band(ratio)[core], rcond=None)
    strength = float(np.hypot(*solution))
    if not strength > 1e-12 or not float(np.std(target)) > 0.0:
        return none
    light = -solution / strength  # brightness falls where the surface rises away from the light

    integrated = _integrate(ratio, light, int(4 * crossover_px) + 8)
    hollows = _blur(ratio, 1.0)
    cues = np.column_stack((band(integrated)[core], band(hollows)[core]))
    gains, *_ = np.linalg.lstsq(cues, target, rcond=None)
    if gains[0] < 0.0:  # direct light contradicts the shape: keep the soft-light cue only
        gains = np.array([0.0, float(cues[:, 1] @ target) / max(float(cues[:, 1] @ cues[:, 1]), 1e-30)])
    fitted = cues @ gains
    if not float(np.std(fitted)) > 0.0:
        return ShadingDetail(none.detail, light, 0.0, 0.0)
    correlation = float(np.corrcoef(fitted, target)[0, 1])
    if correlation < MIN_CORRELATION:
        return ShadingDetail(none.detail, light, correlation, 0.0)

    combined = gains[0] * integrated + gains[1] * hollows
    fine = _blur(combined - _blur(combined, crossover_px), 0.6) * soft
    limited = DETAIL_LIMIT * np.tanh(fine / DETAIL_LIMIT)  # a cast shadow must not dig a trench
    return ShadingDetail(limited.astype(np.float32), light, correlation, float(np.hypot(*gains)))


def shading_relief(gray: np.ndarray, inside: np.ndarray, scale_px: float,
                   light: tuple[float, float] = LIGHT_FROM_ABOVE) -> np.ndarray:
    """A relief from light and shade alone (no depth estimate), for forms up to ``scale_px``.

    For evenly coloured reliefs under ordinary room light: raised parts are brighter
    than the hollows between them, and slopes facing the light are brighter than
    slopes facing away. Both readings are combined in equal parts. The light direction
    cannot be found from the picture alone; it is taken as given (default: from above).
    """
    soft = _soft_mask(inside, scale_px / 3.0)
    ratio = _relative_brightness(gray, 2.0 * scale_px) * soft
    direction = np.array(light, dtype=np.float64) / float(np.hypot(*light))
    integrated = _integrate(ratio, direction, int(4 * scale_px) + 8)
    integrated = integrated - _blur(integrated, scale_px)
    hollows = _blur(ratio, max(scale_px / 15.0, 0.8))

    def unit(values: np.ndarray) -> np.ndarray:
        return values / max(float(np.std(values[inside])), 1e-12)

    return (0.5 * unit(integrated) + 0.5 * unit(hollows)) * soft
