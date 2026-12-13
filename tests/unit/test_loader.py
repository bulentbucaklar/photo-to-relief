"""Height map loading: bit depth, formats, safety, error handling."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from support import png_header, write_image

from photo_to_relief.core.errors import ExportError, HeightMapLoadError
from photo_to_relief.heightmap.heightfield import heightfield_from_array
from photo_to_relief.heightmap.loader import load_height_map, save_height_map


def all_16bit_levels() -> np.ndarray:
    return np.arange(65536, dtype=np.uint16).reshape(256, 256)


def test_16bit_png_keeps_every_level(tmp_path):
    source = all_16bit_levels()
    path = write_image(tmp_path / "levels.png", source)
    assert png_header(path)[2] == 16, "fixture must really be a 16-bit PNG"

    loaded = load_height_map(path)

    assert loaded.source.dtype == "uint16"
    assert loaded.source.bit_depth == 16
    assert loaded.data.dtype == np.float32
    assert np.unique(loaded.data).size == 65536, "16-bit data collapsed to fewer levels"
    recovered = np.rint(loaded.data.astype(np.float64) * 65535.0).astype(np.uint16)
    assert np.array_equal(recovered, source)
    assert loaded.nominal_range == (0.0, 1.0)
    assert loaded.notes == ()


def test_16bit_tiff_keeps_every_level(tmp_path):
    source = all_16bit_levels()
    loaded = load_height_map(write_image(tmp_path / "levels.tif", source))
    assert loaded.source.bit_depth == 16
    assert np.array_equal(np.rint(loaded.data.astype(np.float64) * 65535.0).astype(np.uint16), source)


def test_8bit_png_is_scaled_by_255(tmp_path):
    source = np.arange(256, dtype=np.uint8).reshape(16, 16)
    loaded = load_height_map(write_image(tmp_path / "eight.png", source))
    assert loaded.source.bit_depth == 8
    assert np.array_equal(loaded.data, source.astype(np.float32) / np.float32(255.0))
    assert loaded.data.min() == 0.0 and loaded.data.max() == 1.0


def test_float32_tiff_is_bit_exact(tmp_path):
    rng = np.random.default_rng(3)
    source = rng.random((40, 60), dtype=np.float32)
    loaded = load_height_map(write_image(tmp_path / "float.tif", source))
    assert loaded.source.dtype == "float32"
    assert np.array_equal(loaded.data, source)
    assert loaded.normalized() is loaded.data


def test_npy_float_outside_unit_range_is_mapped_and_reported(tmp_path):
    source = np.linspace(-5.0, 45.0, 12, dtype=np.float64).reshape(3, 4)
    path = tmp_path / "depth.npy"
    np.save(path, source)
    loaded = load_height_map(path)
    assert loaded.nominal_range == (-5.0, 45.0)
    normalized = loaded.normalized()
    assert normalized.min() == 0.0 and normalized.max() == 1.0
    assert any("mapped to normalized height" in note for note in loaded.notes)
    assert any("64-bit float" in note for note in loaded.notes)


def test_non_ascii_path(tmp_path):
    path = write_image(tmp_path / "çizimler ölçü" / "yükseklik haritası.png", all_16bit_levels())
    assert load_height_map(path).cols == 256


def test_grey_stored_as_rgb_is_taken_exactly(tmp_path):
    grey = all_16bit_levels()
    loaded = load_height_map(write_image(tmp_path / "rgb.png", np.dstack((grey, grey, grey))))
    assert loaded.source.channels == 3
    assert np.array_equal(np.rint(loaded.data.astype(np.float64) * 65535.0).astype(np.uint16), grey)
    assert loaded.notes == ()


def test_colour_image_uses_luma_and_says_so(tmp_path):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :, 2] = 255  # OpenCV order is BGR: pure red
    loaded = load_height_map(write_image(tmp_path / "red.png", image))
    assert np.allclose(loaded.data, 0.2126, atol=1e-6)
    assert any("Rec. 709" in note for note in loaded.notes)


def test_transparency_is_reported(tmp_path):
    image = np.full((4, 4, 4), 200, dtype=np.uint8)
    image[0, 0, 3] = 0
    loaded = load_height_map(write_image(tmp_path / "alpha.png", image))
    assert any("alpha" in note for note in loaded.notes)
    assert np.allclose(loaded.data, 200 / 255)


def test_jpeg_is_flagged_lossy(tmp_path):
    image = np.full((16, 16), 128, dtype=np.uint8)
    loaded = load_height_map(write_image(tmp_path / "photo.jpg", image))
    assert loaded.source.lossy_format
    assert any("lossy" in note for note in loaded.notes)


def test_loading_does_not_modify_the_file(tmp_path):
    path = write_image(tmp_path / "original.png", all_16bit_levels())
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_height_map(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert loaded.source.sha256 == before


def test_loaded_data_is_read_only(tmp_path):
    loaded = load_height_map(write_image(tmp_path / "ro.png", all_16bit_levels()))
    with pytest.raises(ValueError):
        loaded.data[0, 0] = 1.0


@pytest.mark.parametrize(
    ("name", "content", "fragment"),
    [
        ("missing.png", None, "not found"),
        ("empty.png", b"", "empty"),
        ("garbage.png", b"this is not an image at all" * 20, "decode"),
        ("truncated.tif", b"II*\x00\x08\x00", "decode"),
        ("notes.txt", b"hello", "Unsupported file type"),
        ("model.stl", b"solid x", "Unsupported file type"),
    ],
)
def test_unusable_files_raise_clear_errors(tmp_path, name, content, fragment):
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(HeightMapLoadError, match=fragment):
        load_height_map(path)


def test_pickled_npy_is_refused(tmp_path):
    """A .npy holding Python objects must never be unpickled."""
    path = tmp_path / "evil.npy"
    with open(path, "wb") as handle:
        np.save(handle, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(HeightMapLoadError):
        load_height_map(path)


def test_nan_and_inf_are_refused(tmp_path):
    for bad in (np.nan, np.inf):
        array = np.zeros((4, 4), dtype=np.float32)
        array[1, 1] = bad
        path = tmp_path / "bad.npy"
        np.save(path, array)
        with pytest.raises(HeightMapLoadError, match="NaN or infinite"):
            load_height_map(path)


def test_too_small_and_wrong_shape_are_refused():
    with pytest.raises(HeightMapLoadError, match="at least 2 x 2"):
        heightfield_from_array(np.zeros((1, 5), dtype=np.uint16))
    with pytest.raises(HeightMapLoadError, match="2-D"):
        heightfield_from_array(np.zeros(5, dtype=np.uint16))
    with pytest.raises(HeightMapLoadError, match="Unsupported sample type"):
        heightfield_from_array(np.zeros((4, 4), dtype=np.int16))
    with pytest.raises(HeightMapLoadError, match="channels"):
        heightfield_from_array(np.zeros((4, 4, 5), dtype=np.uint8))


def test_pixel_limit_is_enforced(tmp_path):
    path = write_image(tmp_path / "big.png", np.zeros((100, 100), dtype=np.uint8))
    with pytest.raises(HeightMapLoadError, match="limit"):
        load_height_map(path, max_pixels=5000)


def test_constant_float_outside_range_becomes_zero_height():
    loaded = heightfield_from_array(np.full((3, 3), 7.5, dtype=np.float32))
    assert np.array_equal(loaded.normalized(), np.zeros((3, 3), dtype=np.float32))
    assert any("normalized height 0" in note for note in loaded.notes)


@pytest.mark.parametrize("extension", [".png", ".tif"])
def test_save_16bit_round_trip_is_exact(tmp_path, extension):
    levels = all_16bit_levels()
    normalized = levels.astype(np.float32) / np.float32(65535.0)
    path = save_height_map(tmp_path / f"out{extension}", normalized, bit_depth=16)
    if extension == ".png":
        assert png_header(path)[2] == 16
    reloaded = load_height_map(path)
    assert np.array_equal(reloaded.data, normalized)
    assert not (tmp_path / f"out{extension}.partial").exists()


@pytest.mark.parametrize("extension", [".tif", ".npy"])
def test_save_float32_round_trip_is_exact(tmp_path, extension):
    data = np.random.default_rng(11).random((33, 21), dtype=np.float32)
    reloaded = load_height_map(save_height_map(tmp_path / f"f{extension}", data, bit_depth=32))
    assert np.array_equal(reloaded.data, data)


def test_save_refuses_lossy_and_impossible_formats(tmp_path):
    data = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ExportError, match="lossless"):
        save_height_map(tmp_path / "h.jpg", data)
    with pytest.raises(ExportError, match="PNG cannot store"):
        save_height_map(tmp_path / "h.png", data, bit_depth=32)
    with pytest.raises(ExportError, match="bit depth"):
        save_height_map(tmp_path / "h.tif", data, bit_depth=8)
