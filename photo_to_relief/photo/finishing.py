"""Panel outline, frameless clean edges and tool clean-up of a depth map.

Depth maps here are cut depths in millimetres below the stock face (0 = uncut face,
larger = deeper), on the output grid: row 0 is the top edge of the panel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from photo_to_relief.cnc.tool_reach import ToolReachReport, analyse_tool_reach
from photo_to_relief.photo.parameters import PanelShape, PhotoReliefParameters

#: Arch panels: the niche floor starts this far below the stock face, and the wall
#: between face and niche is a cove of this width.
ARCH_RECESS_MM = 3.0
ARCH_COVE_MM = 8.0
#: Tool clean-up passes (scale to the chosen depth, then make reachable).
CLEAN_PASSES = 3


@dataclass(frozen=True, eq=False)
class PanelGeometry:
    #: Samples that belong to the panel (a round panel leaves the corners of its square out).
    inside: np.ndarray
    #: Distance to the panel outline, positive inside.
    edge_distance_mm: np.ndarray
    #: Arch panels: distance to the arched head of the niche, positive inside the niche.
    niche_distance_mm: np.ndarray | None
    x_mm: np.ndarray
    down_mm: np.ndarray
    width_mm: float
    height_mm: float
    shape: PanelShape


def panel_geometry(shape: PanelShape, width_mm: float, height_mm: float, rows: int, cols: int) -> PanelGeometry:
    x = np.linspace(0.0, width_mm, cols)[np.newaxis, :]
    down = np.linspace(0.0, height_mm, rows)[:, np.newaxis]
    box = np.minimum(np.minimum(x, width_mm - x), np.minimum(down, height_mm - down))
    niche = None
    if shape is PanelShape.ROUND:
        a, b = width_mm / 2.0, height_mm / 2.0
        level = np.hypot((x - a) / a, (down - b) / b)
        gradient = np.hypot((x - a) / a**2, (down - b) / b**2) / np.maximum(level, 1e-9)
        distance = np.where(level < 1e-9, min(a, b), (1.0 - level) / np.maximum(gradient, 1e-12))
        inside = level <= 1.0
    else:
        distance = box + np.zeros((rows, cols))
        inside = np.ones((rows, cols), dtype=bool)
        if shape is PanelShape.ARCH:
            radius = width_mm / 2.0
            head = radius - np.hypot(x - radius, down - radius)
            niche = np.where(down <= radius, head, 1e3)
    return PanelGeometry(inside, distance, niche, x, down, width_mm, height_mm, shape)


def _smootherstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def edge_weight(geometry: PanelGeometry, land_mm: float, blend_mm: float) -> np.ndarray:
    """0 on a flat land along the outline, easing to 1 over the blend width."""
    blend = max(blend_mm, 1e-6)

    def ramp(distance: np.ndarray) -> np.ndarray:
        return _smootherstep((distance - land_mm) / blend)

    if geometry.shape is PanelShape.ROUND:
        return ramp(geometry.edge_distance_mm)
    x, down = geometry.x_mm, geometry.down_mm
    return ramp(x) * ramp(geometry.width_mm - x) * ramp(down) * ramp(geometry.height_mm - down)


def ease_to_edge(depth_mm: np.ndarray, geometry: PanelGeometry, params: PhotoReliefParameters) -> tuple[np.ndarray, float]:
    """Frameless clean edge: the relief eases to its own typical level and ends flat there.

    No relief is cut off by the panel edge (no thin tips, no tear-out where the tool
    leaves the stock). Returns the depth map and the level the outline ends on.
    """
    depth = depth_mm.astype(np.float64)
    cove = None
    if geometry.niche_distance_mm is not None:
        recess = min(ARCH_RECESS_MM, 0.15 * params.relief_depth_mm)
        cove = np.clip(geometry.niche_distance_mm / ARCH_COVE_MM, 0.0, 1.0) ** 0.7
        depth = (recess + depth * (params.relief_depth_mm - recess) / params.relief_depth_mm) * cove
    distance = geometry.edge_distance_mm
    ring = geometry.inside & (distance > params.edge_land_mm + params.edge_blend_mm + 5.0) & (distance < params.edge_band_mm)
    if cove is not None:
        ring &= cove >= 1.0
    if ring.sum() < 16:
        ring = geometry.inside if cove is None else geometry.inside & (cove >= 1.0)
    level = float(np.median(depth[ring]))
    target = level if cove is None else level * cove
    weight = edge_weight(geometry, params.edge_land_mm, params.edge_blend_mm)
    return target + (depth - target) * weight, level


def _reach(depth_mm: np.ndarray, pitch_x: float, pitch_y: float, params: PhotoReliefParameters) -> ToolReachReport:
    return analyse_tool_reach(-depth_mm, pitch_x, pitch_y, params.tool_diameter_mm, params.tool_type)


def tool_clean(
    depth_mm: np.ndarray, geometry: PanelGeometry, pitch_x_mm: float, pitch_y_mm: float, params: PhotoReliefParameters
) -> tuple[np.ndarray, ToolReachReport]:
    """Make every point reachable by the finishing tool and put the highest point on the stock face.

    Pits and grooves the tool cannot enter are filled up to where it can (never the
    other way round: no material the picture shows is removed). Outside a round panel
    there is no material while the tool is checked; afterwards that area is filled at
    rim level so the block has a closed, plain surround.
    """
    inside = geometry.inside
    depth = depth_mm.astype(np.float64)
    void = params.relief_depth_mm + params.tool_diameter_mm
    for _ in range(CLEAN_PASSES):
        low = float(depth[inside].min())
        span = max(float(depth[inside].max()) - low, 1e-9)
        depth = (depth - low) * (params.relief_depth_mm / span)
        open_surround = np.where(inside, depth, void)
        depth = open_surround - _reach(open_surround, pitch_x_mm, pitch_y_mm, params).uncut_mm
    depth = np.clip(depth - float(depth[inside].min()), 0.0, None)
    if not inside.all():
        rim = inside & (geometry.edge_distance_mm < 3.0)
        depth = np.where(inside, depth, float(np.median(depth[rim])))
        depth = depth - _reach(depth, pitch_x_mm, pitch_y_mm, params).uncut_mm
        depth = np.clip(depth - float(depth[inside].min()), 0.0, None)
    return depth, _reach(depth, pitch_x_mm, pitch_y_mm, params)
