"""Tool reachability: which parts of a height surface a given cutter can actually reach.

A tool of finite size cannot enter a valley narrower than itself. The surface it
leaves is the morphological closing of the target surface with the tool tip shape:

* lower the tool at every position until it touches the surface
  (``centre(x) = max_u (z(x + u) - drop(u))``);
* the cut surface is the lower envelope of the tool over all those positions
  (``cut(y) = min_u (centre(y + u) + drop(u))``).

``cut - z`` is the material the tool leaves behind. It is zero on convex shapes and
on valleys wider than the tool, and positive in grooves and internal corners the tool
cannot enter. This is a geometric bound for a 3-axis tool approaching along Z; it
says nothing about feeds, deflection or tool length.

Large grids are analysed on a coarser grid (block minimum, which keeps narrow
valleys). The report states the pitch that was analysed.

Accuracy is that of the sample grid: next to a near-vertical wall the result can be
off by about the height the surface changes over one sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from photo_to_relief.cnc.material_profiles import ToolType
from photo_to_relief.core.errors import ParameterError

#: The tool radius is resolved with at most this many samples; finer grids are reduced.
MAX_RADIUS_SAMPLES = 16
#: Upper bound for samples x tool footprint samples (bounds the running time to seconds).
MAX_OPERATIONS = 1_500_000_000
#: Residual material below this is treated as reachable. A tenth of a millimetre is in the
#: range of the scallops a finishing pass leaves and is removed by sanding.
DEFAULT_TOLERANCE_MM = 0.1


@dataclass(eq=False)
class ToolReachReport:
    tool_diameter_mm: float
    tool_type: ToolType
    #: Sample spacing of the analysed grid (equal to the input pitch unless reduced).
    analysed_pitch_x_mm: float
    analysed_pitch_y_mm: float
    tolerance_mm: float
    #: Largest thickness of material the tool cannot remove.
    max_uncut_mm: float
    #: Fraction of the plan area where uncut material exceeds the tolerance.
    uncut_fraction: float
    #: Uncut material per analysed sample, in millimetres.
    uncut_mm: np.ndarray

    @property
    def analysed_pitch_mm(self) -> float:
        return max(self.analysed_pitch_x_mm, self.analysed_pitch_y_mm)

    @property
    def reachable(self) -> bool:
        return self.max_uncut_mm <= self.tolerance_mm


def tool_drop(distance_mm: np.ndarray, radius_mm: float, tool_type: ToolType) -> np.ndarray:
    """Height of the tool surface above its lowest point at a horizontal distance from the axis."""
    if tool_type is ToolType.FLAT_END:
        return np.zeros_like(distance_mm)
    if tool_type is ToolType.V_BIT:
        return distance_mm.copy()  # 90 degree included angle
    # Ball nose; a tapered ball nose is treated by its tip radius.
    return radius_mm - np.sqrt(np.clip(radius_mm**2 - distance_mm**2, 0.0, None))


def _block_minimum(z: np.ndarray, factor: int) -> np.ndarray:
    rows, cols = z.shape
    pad_r, pad_c = (-rows) % factor, (-cols) % factor
    if pad_r or pad_c:
        z = np.pad(z, ((0, pad_r), (0, pad_c)), mode="edge")
    return z.reshape(z.shape[0] // factor, factor, z.shape[1] // factor, factor).min(axis=(1, 3))


def analyse_tool_reach(
    z_mm: np.ndarray,
    pitch_x_mm: float,
    pitch_y_mm: float,
    tool_diameter_mm: float,
    tool_type: ToolType,
    *,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> ToolReachReport:
    """Compute the material a tool cannot remove from surface ``z_mm`` (heights on a regular grid)."""
    if z_mm.ndim != 2:
        raise ParameterError("Tool reach analysis needs a 2-D height grid.")
    if not (pitch_x_mm > 0.0 and pitch_y_mm > 0.0):
        raise ParameterError("Sample pitch must be positive.")
    if not tool_diameter_mm > 0.0:
        raise ParameterError("Tool diameter must be positive.")
    radius = tool_diameter_mm / 2.0

    radius_samples = radius / min(pitch_x_mm, pitch_y_mm)
    factor = max(1, math.ceil(radius_samples / MAX_RADIUS_SAMPLES))
    # Work is (samples / f^2) x (footprint / f^2); reduce further until it fits the budget.
    while (z_mm.size / factor**2) * max(math.pi * (radius_samples / factor) ** 2, 1.0) * 2.0 > MAX_OPERATIONS:
        factor += 1
    surface = np.asarray(z_mm, dtype=np.float64)
    if factor > 1:
        surface = _block_minimum(surface, factor)
    step_x, step_y = pitch_x_mm * factor, pitch_y_mm * factor

    reach_x, reach_y = int(radius / step_x + 1e-9), int(radius / step_y + 1e-9)
    offsets: list[tuple[int, int, float]] = []
    for dy in range(-reach_y, reach_y + 1):
        for dx in range(-reach_x, reach_x + 1):
            distance = math.hypot(dx * step_x, dy * step_y)
            # Strictly inside the tool outline: on the outline itself a ball is vertical,
            # and counting that sample would make a wall block the tool one sample early.
            if distance < radius - 1e-9 or (dx == 0 and dy == 0):
                drop = float(tool_drop(np.array([distance]), radius, tool_type)[0])
                offsets.append((dy, dx, drop))

    rows, cols = surface.shape

    # Tool positions are needed up to one tool radius beyond the model edge (a slope that
    # falls toward the edge is cut by a tool centred outside it). Beyond the edge there is
    # no material, so the surface is extended with -inf there.
    wide_rows, wide_cols = rows + 2 * reach_y, cols + 2 * reach_x
    padded = np.full((wide_rows + 2 * reach_y, wide_cols + 2 * reach_x), -np.inf)
    padded[2 * reach_y : 2 * reach_y + rows, 2 * reach_x : 2 * reach_x + cols] = surface
    centre = np.full((wide_rows, wide_cols), -np.inf)
    for dy, dx, drop in offsets:
        window = padded[reach_y + dy : reach_y + dy + wide_rows, reach_x + dx : reach_x + dx + wide_cols]
        np.maximum(centre, window - drop, out=centre)
    del padded

    cut = np.full(surface.shape, np.inf)
    for dy, dx, drop in offsets:
        window = centre[reach_y + dy : reach_y + dy + rows, reach_x + dx : reach_x + dx + cols]
        np.minimum(cut, window + drop, out=cut)

    uncut = np.clip(cut - surface, 0.0, None)
    return ToolReachReport(
        tool_diameter_mm=tool_diameter_mm,
        tool_type=tool_type,
        analysed_pitch_x_mm=step_x,
        analysed_pitch_y_mm=step_y,
        tolerance_mm=tolerance_mm,
        max_uncut_mm=float(uncut.max()),
        uncut_fraction=float((uncut > tolerance_mm).mean()),
        uncut_mm=uncut.astype(np.float32),
    )
