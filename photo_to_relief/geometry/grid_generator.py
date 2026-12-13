"""Physical X/Y coordinates of the top-surface grid.

Convention (docs/GEOMETRY_CONVENTIONS.md):

* X grows to the right of the image, Y grows upward, Z grows toward the viewer.
* Image row 0 (top) lies at the largest Y. Seen from +Z the model shows the image
  exactly as it was loaded, never mirrored.
* Height samples sit on vertices. The first and last sample of each axis lie exactly
  on the edges of the relief area, so the bounding box equals the requested size.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from photo_to_relief.core.errors import ParameterError

#: Grid lines added on each side of an axis when a border is present.
BORDER_RINGS = 2


@dataclass(frozen=True, eq=False)
class GridAxes:
    #: X of each grid column, strictly increasing from 0 to the model width.
    xs: np.ndarray
    #: Y of each grid row, strictly decreasing from the model height to 0.
    ys: np.ndarray
    #: Rows and columns of the grid that carry relief samples (border rings excluded).
    relief_rows: slice
    relief_cols: slice
    border_width_mm: float

    @property
    def n_rows(self) -> int:
        return int(self.ys.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.xs.shape[0])


def _axis(length_mm: float, samples: int, border_mm: float) -> np.ndarray:
    """Increasing coordinates along one axis.

    Without a border: ``samples`` values from 0 to ``length_mm``.
    With a border of width ``b``: a flat frame from 0 to ``b - t``, a transition of
    width ``t`` up to the first relief sample at ``b``, the relief samples from ``b``
    to ``length - b``, and the mirrored transition and frame. ``t`` is one sample
    pitch, at most half the border, so the frame keeps a flat face and the step to
    the relief has a finite slope instead of a zero-width wall.
    """
    if border_mm <= 0.0:
        return np.linspace(0.0, length_mm, samples)
    inner_length = length_mm - 2.0 * border_mm
    if inner_length <= 0.0:
        raise ParameterError("The border leaves no room for the relief.")
    inner = np.linspace(border_mm, length_mm - border_mm, samples)
    transition = min(inner_length / (samples - 1), border_mm / 2.0)
    return np.concatenate(
        (
            [0.0, border_mm - transition],
            inner,
            [length_mm - border_mm + transition, length_mm],
        )
    )


def build_axes(
    width_mm: float,
    height_mm: float,
    relief_rows: int,
    relief_cols: int,
    border_width_mm: float = 0.0,
) -> GridAxes:
    """Create grid coordinates for a model of ``width_mm x height_mm`` overall size."""
    if relief_rows < 2 or relief_cols < 2:
        raise ParameterError("The relief grid needs at least 2 x 2 samples.")
    if width_mm <= 0.0 or height_mm <= 0.0:
        raise ParameterError("Model width and height must be positive.")
    if border_width_mm < 0.0:
        raise ParameterError("Border width must not be negative.")

    xs = _axis(width_mm, relief_cols, border_width_mm)
    ys = _axis(height_mm, relief_rows, border_width_mm)[::-1].copy()
    if not (bool(np.all(np.diff(xs) > 0.0)) and bool(np.all(np.diff(ys) < 0.0))):
        raise ParameterError(
            "Grid coordinates are not strictly monotonic: the sample spacing is below "
            "floating-point resolution for these dimensions."
        )
    rings = BORDER_RINGS if border_width_mm > 0.0 else 0
    return GridAxes(
        xs=xs,
        ys=ys,
        relief_rows=slice(rings, rings + relief_rows),
        relief_cols=slice(rings, rings + relief_cols),
        border_width_mm=float(border_width_mm),
    )
