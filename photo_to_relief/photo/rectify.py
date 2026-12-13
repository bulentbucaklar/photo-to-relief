"""Cut the panel out of the photograph and remove perspective."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from photo_to_relief.core.errors import InvalidInputError
from photo_to_relief.photo.parameters import PhotoRegion, Point


def load_colour(path: str | Path) -> tuple[np.ndarray, str]:
    """Read a picture as 8-bit RGB. Returns the picture and the SHA-256 of the file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise InvalidInputError(f"Picture not found: {file_path}")
    raw = np.fromfile(file_path, dtype=np.uint8)
    picture = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if picture is None:
        raise InvalidInputError(f"Cannot decode {file_path.name} as a picture.")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), hashlib.sha256(raw.tobytes()).hexdigest()


def fill_masks(rgb: np.ndarray, polygons: tuple[tuple[Point, ...], ...]) -> np.ndarray:
    """Replace what lies inside the polygons by a smooth fill from the pixels around them."""
    if not polygons:
        return rgb
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.round(np.array(polygon, dtype=np.float64)).astype(np.int32)], 255)
    hole = mask > 0
    if not hole.any():
        return rgb
    if hole.all():
        raise InvalidInputError("The masks cover the whole picture.")
    picture = rgb.astype(np.float32)

    def blur(values: np.ndarray, sigma: float) -> np.ndarray:
        return cv2.GaussianBlur(values, (0, 0), sigma)

    # Start every hole pixel from the nearest pixel outside the masks, so a hole of any size
    # (also one touching the picture edge) begins with the colours around it.
    distance, labels = cv2.distanceTransformWithLabels(hole.astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    rows, cols = np.nonzero(~hole)
    lookup = np.zeros((int(labels.max()) + 1, 3), dtype=np.float32)
    lookup[labels[rows, cols]] = picture[rows, cols]
    filled = np.where(hole[..., np.newaxis], lookup[labels], picture)
    # Relax inside the hole from coarse to fine; outside stays as it is.
    sigma = max(3.0, float(distance.max()) / 2.0)
    while sigma >= 3.0:
        for _ in range(2):
            filled = np.where(hole[..., np.newaxis], blur(filled, sigma), picture)
        sigma /= 2.0
    seam = np.clip(blur(hole.astype(np.float32), 2.0) * 2.0, 0.0, 1.0)[..., np.newaxis]
    return np.rint(picture * (1.0 - seam) + filled * seam).astype(np.uint8)


def rectify_panel(rgb: np.ndarray, region: PhotoRegion, aspect: float) -> np.ndarray:
    """The panel alone, seen head-on, at the photograph's own resolution.

    ``aspect`` is the panel's true width / height. An ellipse is sampled over its
    bounding box (a square picture), which undoes the foreshortening of a tilted disc.
    """
    if region.ellipse is not None:
        cx, cy, rx, ry = region.ellipse
        side = int(2 * max(rx, ry))
        t = (np.arange(side) + 0.5) / side * 2.0 - 1.0
        map_x = np.tile((cx + rx * t - 0.5).astype(np.float32), (side, 1))
        map_y = np.tile((cy + ry * t - 0.5).astype(np.float32)[:, np.newaxis], (1, side))
        return cv2.remap(rgb, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    corners = np.array(region.corners, dtype=np.float64)
    top_left, top_right, bottom_right, bottom_left = corners
    rows = int(round(0.5 * (np.linalg.norm(bottom_left - top_left) + np.linalg.norm(bottom_right - top_right))))
    rows = max(rows, 2)
    cols = max(int(round(rows * aspect)), 2)
    inset_x, inset_y = region.inset * cols, region.inset * rows
    target = np.array([[-inset_x, -inset_y], [cols + inset_x, -inset_y],
                       [cols + inset_x, rows + inset_y], [-inset_x, rows + inset_y]])
    matrix = cv2.getPerspectiveTransform(corners.astype(np.float32), target.astype(np.float32))
    # The corners are given on pixel edges; OpenCV addresses pixel centres.
    to_edges = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    to_centres = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
    return cv2.warpPerspective(rgb, to_centres @ matrix @ to_edges, (cols, rows),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
