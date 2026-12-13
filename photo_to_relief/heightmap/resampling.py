"""Height map resampling with the corner-aligned convention used by the mesh grid.

Sample ``0`` and sample ``n - 1`` of the source sit on the edges of the relief area,
and so do the first and last samples of the result. Interpolation is implemented
here in NumPy rather than through an image library so the arithmetic is fixed and
reproducible.

Resampling only happens when the requested mesh grid differs from the source grid.
Upsampling interpolates; it adds vertices, not detail.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from photo_to_relief.core.errors import ParameterError


def _axis_weights(source: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Lower source index and blend factor for each target sample along one axis."""
    position = np.linspace(0.0, float(source - 1), target)
    lower = np.minimum(np.floor(position).astype(np.int64), source - 2)
    return lower, position - lower


def resample_align_corners(
    heights: np.ndarray,
    rows: int,
    cols: int,
    *,
    antialias: bool = True,
) -> np.ndarray:
    """Bilinear resampling to ``(rows, cols)`` with coincident corner samples.

    Returns the input array itself when the shape already matches. When reducing
    resolution with ``antialias`` a Gaussian low-pass of
    ``sigma = (factor - 1) / 2`` source samples is applied first along the reduced
    axis, so fine detail is averaged instead of aliased.
    """
    if heights.ndim != 2:
        raise ParameterError("resample: height data must be 2-D.")
    source_rows, source_cols = heights.shape
    if rows < 2 or cols < 2:
        raise ParameterError("resample: target grid needs at least 2 x 2 samples.")
    if (source_rows, source_cols) == (rows, cols):
        return heights

    work = np.asarray(heights, dtype=np.float64)
    if antialias:
        factor_rows = (source_rows - 1) / (rows - 1)
        factor_cols = (source_cols - 1) / (cols - 1)
        if factor_rows > 1.0:
            work = ndimage.gaussian_filter1d(
                work, (factor_rows - 1.0) / 2.0, axis=0, mode="nearest"
            )
        if factor_cols > 1.0:
            work = ndimage.gaussian_filter1d(
                work, (factor_cols - 1.0) / 2.0, axis=1, mode="nearest"
            )

    if cols != source_cols:
        lower, blend = _axis_weights(source_cols, cols)
        work = work[:, lower] * (1.0 - blend) + work[:, lower + 1] * blend
    if rows != source_rows:
        lower, blend = _axis_weights(source_rows, rows)
        blend = blend[:, np.newaxis]
        work = work[lower, :] * (1.0 - blend) + work[lower + 1, :] * blend
    return work.astype(np.float32)


def smooth_gaussian(heights: np.ndarray, sigma_rows: float, sigma_cols: float) -> np.ndarray:
    """Gaussian smoothing with per-axis standard deviation in samples (edge-replicated)."""
    if sigma_rows < 0.0 or sigma_cols < 0.0:
        raise ParameterError("smooth: sigma must not be negative.")
    if sigma_rows == 0.0 and sigma_cols == 0.0:
        return heights
    smoothed = ndimage.gaussian_filter(
        np.asarray(heights, dtype=np.float64), sigma=(sigma_rows, sigma_cols), mode="nearest"
    )
    return smoothed.astype(np.float32)
