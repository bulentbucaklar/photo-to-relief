"""Relative depth from a picture.

The estimator answers one question: which parts of the scene are nearer to the
camera. Its output is relative (no unit, no scale) and is never used as a physical
height directly; the photo relief pipeline turns it into millimetres through explicit
parameters. Nothing here creates geometry.

Models sit behind :class:`DepthEstimator`, so another model can replace the current
one without touching the pipeline. Inference runs locally; no picture leaves the
machine.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Protocol

import cv2
import numpy as np

from photo_to_relief.ai.model_manager import download_model, is_installed, model_directory
from photo_to_relief.ai.model_registry import DEFAULT_DEPTH_MODEL, DepthModelSpec, get_model
from photo_to_relief.core.errors import PhotoToReliefError
from photo_to_relief.core.logging_setup import get_logger

log = get_logger(__name__)

#: The vision transformer works on 14 x 14 pixel patches.
PATCH = 14
LOW_SIDE, HIGH_SIDE = 518, 1036


class DepthEstimator(Protocol):
    """Anything that turns a picture into relative depth.

    ``estimate(rgb, short_side)`` takes an 8-bit RGB picture and the length, in network
    pixels, its shorter side is scaled to; it returns relative depth as ``float32`` of
    the picture's size, larger meaning nearer.
    """

    name: str
    estimate: Callable[..., np.ndarray]


class TransformersDepthEstimator:
    """Depth Anything through the ``transformers`` library, on GPU when available."""

    def __init__(self, spec: DepthModelSpec, device: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as exc:
            raise PhotoToReliefError(
                "Depth estimation needs the 'torch' and 'transformers' packages.") from exc
        directory = model_directory(spec)
        self._torch = torch
        self.name = spec.name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        processor = AutoImageProcessor.from_pretrained(str(directory), local_files_only=True)
        self._mean = np.array(processor.image_mean, dtype=np.float32)
        self._std = np.array(processor.image_std, dtype=np.float32)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            str(directory), local_files_only=True).to(self.device).eval()
        log.info("%s loaded on %s", spec.name, self.device)

    def estimate(self, rgb: np.ndarray, short_side: int = LOW_SIDE) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise PhotoToReliefError("Depth estimation needs an 8-bit RGB picture.")
        rows, cols = rgb.shape[:2]
        scale = short_side / min(rows, cols)
        net_rows = max(int(round(rows * scale / PATCH)), 1) * PATCH
        net_cols = max(int(round(cols * scale / PATCH)), 1) * PATCH
        resized = cv2.resize(rgb, (net_cols, net_rows), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        tensor = self._torch.from_numpy(((resized - self._mean) / self._std).transpose(2, 0, 1)[np.newaxis])
        with self._torch.no_grad():
            predicted = self._model(pixel_values=tensor.to(self.device)).predicted_depth[0]
        depth = predicted.float().cpu().numpy()
        return cv2.resize(depth, (cols, rows), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def load_estimator(spec: DepthModelSpec, device: str | None = None) -> DepthEstimator:
    """Load an installed model. Never downloads."""
    if not is_installed(spec):
        raise PhotoToReliefError(
            f"{spec.name} is not installed (expected in {model_directory(spec)}). "
            "Download it once with:  photo-to-relief models --download")
    return TransformersDepthEstimator(spec, device)


class DepthModelSource:
    """The depth model of a running application: loaded on first use, then kept.

    Loading takes seconds and the model is the same for every picture, so an interactive
    session asks here instead of loading it for each build. Only a model whose weights
    may be used commercially can be named (the registry refuses the others).
    """

    def __init__(self, key: str = DEFAULT_DEPTH_MODEL, device: str | None = None) -> None:
        self.spec = get_model(key)
        self._device = device
        self._estimator: DepthEstimator | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def installed(self) -> bool:
        return is_installed(self.spec)

    def download(self) -> None:
        """Fetch the model files. The only network access; called on an explicit request."""
        download_model(self.spec)

    def get(self) -> DepthEstimator:
        with self._lock:
            if self._estimator is None:
                self._estimator = load_estimator(self.spec, self._device)
            return self._estimator


def to_unit_range(values: np.ndarray, low_percentile: float = 0.5, high_percentile: float = 99.9) -> np.ndarray:
    """Scale to 0..1 between two percentiles, clipping the few values outside."""
    low, high = np.percentile(values, [low_percentile, high_percentile])
    if high <= low:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip((values.astype(np.float64) - low) / (high - low), 0.0, 1.0).astype(np.float32)


def fuse_scales(low: np.ndarray, high: np.ndarray, blend_sigma: float) -> np.ndarray:
    """Overall shape from the coarse pass, fine detail from the fine pass.

    A small input shows the network the whole object, which gives a consistent
    overall shape; a large input resolves detail but can lose the big picture. The
    fine pass is first brought to the scale of the coarse one (least squares), then
    its low frequencies are replaced by those of the coarse pass.
    """
    low64, high64 = low.astype(np.float64), high.astype(np.float64)
    centred = high64 - high64.mean()
    gain = float((centred * (low64 - low64.mean())).sum() / max(float((centred * centred).sum()), 1e-20))
    matched = centred * gain + low64.mean()
    fused = cv2.GaussianBlur(low64, (0, 0), blend_sigma) + (matched - cv2.GaussianBlur(matched, (0, 0), blend_sigma))
    return fused.astype(np.float32)


def estimate_shift_averaged(estimator: DepthEstimator, rgb: np.ndarray, short_side: int) -> np.ndarray:
    """Average four passes whose patch grids are offset by half a patch.

    A vision transformer leaves a faint ripple at the period of its patch grid. Moving
    the picture by half a patch in x, in y and in both puts the ripple in antiphase, so
    the average keeps the depth and loses the ripple.
    """
    rows, cols = rgb.shape[:2]
    scale = short_side / min(rows, cols)
    net_rows = max(int(round(rows * scale / PATCH)), 1) * PATCH
    net_cols = max(int(round(cols * scale / PATCH)), 1) * PATCH
    resized = cv2.resize(rgb, (net_cols, net_rows), interpolation=cv2.INTER_CUBIC)
    half = PATCH // 2
    total = np.zeros((net_rows, net_cols), dtype=np.float64)
    for dy in (0, half):
        for dx in (0, half):
            padded = np.pad(resized, ((dy, PATCH - dy), (dx, PATCH - dx), (0, 0)), mode="reflect")
            depth = estimator.estimate(padded, short_side=min(padded.shape[:2]))
            total += depth[dy : dy + net_rows, dx : dx + net_cols]
    return cv2.resize((total / 4.0).astype(np.float32), (cols, rows), interpolation=cv2.INTER_CUBIC)


def estimate_fused(estimator: DepthEstimator, rgb: np.ndarray) -> np.ndarray:
    """Two scales (coarse for shape, fine for detail) fused into one relative depth map."""
    low = estimate_shift_averaged(estimator, rgb, LOW_SIDE)
    if min(rgb.shape[:2]) < LOW_SIDE * 1.3:
        return low
    high = estimate_shift_averaged(estimator, rgb, min(HIGH_SIDE, int(min(rgb.shape[:2]) * 1.5)))
    return fuse_scales(low, high, blend_sigma=0.03 * max(rgb.shape[:2]))
