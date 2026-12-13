"""AI model registry and depth estimation: licence gate, model files, estimator contract."""

from __future__ import annotations

import numpy as np
import pytest

from photo_to_relief.ai.depth_estimation import fuse_scales, load_estimator, to_unit_range
from photo_to_relief.ai.model_manager import is_installed, model_directory
from photo_to_relief.ai.model_registry import (
    DEFAULT_DEPTH_MODEL,
    REGISTRY,
    ModelLicenseError,
    get_model,
)
from photo_to_relief.core.errors import PhotoToReliefError


def test_default_model_is_commercially_usable_and_documented():
    spec = get_model(DEFAULT_DEPTH_MODEL)
    assert spec.commercial_use
    assert spec.weights_license == "Apache-2.0" and spec.code_license == "Apache-2.0"
    assert spec.license_source.startswith("https://") and spec.verified_on
    assert "model.safetensors" in spec.files, "weights must be safetensors: no code is executed on load"


@pytest.mark.parametrize("key", [key for key, spec in REGISTRY.items() if not spec.commercial_use])
def test_non_commercial_models_are_listed_but_cannot_be_selected(key):
    assert REGISTRY[key].weights_license.startswith("CC-BY-NC")
    with pytest.raises(ModelLicenseError, match="commercial"):
        get_model(key)


def test_registry_knows_the_larger_non_commercial_variants():
    assert sum(1 for spec in REGISTRY.values() if not spec.commercial_use) >= 2


def test_unknown_model_is_refused():
    with pytest.raises(PhotoToReliefError, match="Unknown"):
        get_model("some-model-from-the-internet")


def test_model_files_live_outside_the_package(tmp_path, monkeypatch):
    import photo_to_relief

    monkeypatch.setenv("PHOTO_TO_RELIEF_MODELS", str(tmp_path))
    spec = get_model(DEFAULT_DEPTH_MODEL)
    directory = model_directory(spec)
    assert directory.parent == tmp_path
    assert str(directory).find(str(photo_to_relief.__path__[0])) == -1
    assert not is_installed(spec)
    with pytest.raises(PhotoToReliefError, match="not installed"):
        load_estimator(spec)


def test_scale_fusion_takes_shape_from_low_and_detail_from_high():
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)
    shape = np.sin(x / 40.0) + np.cos(y / 30.0)
    detail = 0.05 * np.sin(x * 1.3)
    low = shape.copy()  # coarse pass: right shape, no detail
    high = 3.0 * (shape * 0.6 + detail) + 7.0  # fine pass: other scale and offset, weaker shape, has detail
    fused = fuse_scales(low, high, blend_sigma=6.0)
    assert np.corrcoef(fused.ravel(), (shape + detail * 3.0 / 1.8).ravel())[0, 1] > 0.99
    smooth_error = np.abs(fused - shape)
    assert smooth_error.max() < 0.2, "the overall shape must come from the coarse pass"
    assert np.std(fused - low) > 0.02, "fine detail of the high pass must be present"


def test_unit_range_is_robust_to_outliers():
    values = np.linspace(0.0, 1.0, 10_000, dtype=np.float32).reshape(100, 100).copy()
    values[0, 0], values[-1, -1] = -500.0, 900.0
    scaled = to_unit_range(values, low_percentile=0.5, high_percentile=99.5)
    assert scaled.min() == 0.0 and scaled.max() == 1.0
    assert 0.4 < scaled[50, 50] < 0.6


def test_real_model_sees_a_dome_as_a_dome():
    """Runs only where the model and PyTorch are installed."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    spec = get_model(DEFAULT_DEPTH_MODEL)
    if not is_installed(spec):
        pytest.skip("depth model not installed")
    y, x = np.mgrid[0:420, 0:420].astype(np.float32)
    radius = np.hypot(x - 210, y - 210) / 170.0
    height = np.sqrt(np.clip(1.0 - radius**2, 0.0, 1.0))
    gy, gx = np.gradient(height * 60.0)
    shade = np.clip(0.55 + 0.4 * (-(gx * -0.6 + gy * -0.8)) / np.sqrt(gx**2 + gy**2 + 1.0), 0, 1)
    picture = np.dstack([shade * 255] * 3).astype(np.uint8)
    estimator = load_estimator(spec)
    depth = estimator.estimate(picture, short_side=518)
    assert depth.shape == height.shape and depth.dtype == np.float32
    assert np.corrcoef(depth.ravel(), height.ravel())[0, 1] > 0.6, "nearer must be larger"
    again = estimator.estimate(picture, short_side=518)
    assert np.abs(again - depth).max() <= 1e-3 * np.ptp(depth), "inference must be repeatable"
