"""Reading where the panel is in the picture from command-line text.

    corners:  "x,y;x,y;x,y;x,y"   top left, top right, bottom right, bottom left (pixels)
    ellipse:  "cx,cy,rx,ry"       centre and radii of a round panel (pixels)
    light:    "x,y"               direction towards the light (x right, y down)
"""

from __future__ import annotations

import math

from photo_to_relief.core.errors import ParameterError
from photo_to_relief.photo.parameters import PhotoRegion, Point


def _numbers(text: str, count: int, what: str) -> tuple[float, ...]:
    parts = [part.strip() for part in text.split(",")]
    try:
        values = tuple(float(part) for part in parts)
    except ValueError:
        raise ParameterError(f"{what}: '{text}' is not a list of numbers.") from None
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise ParameterError(f"{what}: expected {count} numbers separated by commas, got '{text}'.")
    return values


def parse_corners(text: str) -> tuple[Point, Point, Point, Point]:
    """Four picture points in the order top left, top right, bottom right, bottom left."""
    points = [chunk for chunk in text.replace(" ", "").split(";") if chunk]
    if len(points) != 4:
        raise ParameterError(
            f"--corners needs four points 'x,y;x,y;x,y;x,y' (top left, top right, bottom right, bottom left); "
            f"got {len(points)}.")
    corners = tuple(_numbers(point, 2, "--corners") for point in points)
    return corners  # type: ignore[return-value]


def parse_polygon(text: str) -> tuple[Point, ...]:
    """Three or more picture points 'x,y;x,y;x,y...' outlining something in front of the panel."""
    points = [chunk for chunk in text.replace(" ", "").split(";") if chunk]
    if len(points) < 3:
        raise ParameterError(f"--mask needs at least three points 'x,y;x,y;x,y'; got {len(points)}.")
    return tuple(_numbers(point, 2, "--mask") for point in points)  # type: ignore[misc]


def parse_ellipse(text: str) -> tuple[float, float, float, float]:
    """Centre x, centre y, radius x, radius y, in picture pixels."""
    return _numbers(text, 4, "--ellipse")  # type: ignore[return-value]


def parse_light(text: str) -> Point:
    light = _numbers(text, 2, "--light")
    if math.hypot(*light) == 0.0:
        raise ParameterError("--light must be a direction, not 0,0.")
    return light  # type: ignore[return-value]


def whole_picture(rows: int, cols: int) -> tuple[Point, Point, Point, Point]:
    return (0.0, 0.0), (float(cols), 0.0), (float(cols), float(rows)), (0.0, float(rows))


def region_aspect(region: PhotoRegion) -> float:
    """Width / height of the marked area as seen in the picture (opposite sides averaged)."""
    if region.ellipse is not None:
        return region.ellipse[2] / region.ellipse[3]
    assert region.corners is not None
    top_left, top_right, bottom_right, bottom_left = region.corners
    width = 0.5 * (math.dist(top_left, top_right) + math.dist(bottom_left, bottom_right))
    height = 0.5 * (math.dist(top_left, bottom_left) + math.dist(top_right, bottom_right))
    if not height > 0.0:
        raise ParameterError("The marked area has no height.")
    return width / height
