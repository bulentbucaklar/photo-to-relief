"""Height map file input and lossless intermediate output.

Reading never modifies the source file. Files are read into memory and decoded with
OpenCV (``IMREAD_UNCHANGED`` keeps 16-bit and float samples), which also makes
non-ASCII Windows paths work. ``.npy`` is read with ``allow_pickle=False`` so an
imported file can never execute code.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from photo_to_relief.core.errors import ExportError, HeightMapLoadError
from photo_to_relief.heightmap.heightfield import HeightField, heightfield_from_array

IMAGE_EXTENSIONS = frozenset({".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".webp"})
ARRAY_EXTENSIONS = frozenset({".npy"})
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | ARRAY_EXTENSIONS
#: Containers that may have discarded information before we ever saw the data.
LOSSY_EXTENSIONS = frozenset({".jpg", ".jpeg", ".webp"})
LOSSLESS_OUTPUT_EXTENSIONS = frozenset({".png", ".tif", ".tiff", ".npy"})

#: Refuse images larger than this (decompression-bomb and memory guard).
DEFAULT_MAX_PIXELS = 400_000_000


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_height_map(path: str | os.PathLike[str], *, max_pixels: int = DEFAULT_MAX_PIXELS) -> HeightField:
    """Load a height map without changing its bit depth.

    Raises :class:`HeightMapLoadError` with a message meant for the user when the
    file is missing, empty, unsupported, corrupted or larger than ``max_pixels``.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HeightMapLoadError(
            f"Unsupported file type '{extension or file_path.name}'. Supported: {supported}."
        )
    if not file_path.is_file():
        raise HeightMapLoadError(f"File not found: {file_path}")
    try:
        if file_path.stat().st_size == 0:
            raise HeightMapLoadError(f"File is empty: {file_path}")
        if extension in ARRAY_EXTENSIONS:
            array = _read_npy(file_path)
        else:
            array = read_image_file(file_path)
        digest = file_sha256(file_path)
    except OSError as exc:
        raise HeightMapLoadError(f"Cannot read {file_path}: {exc}") from exc

    pixels = int(array.shape[0]) * int(array.shape[1]) if array.ndim >= 2 else 0
    if pixels > max_pixels:
        raise HeightMapLoadError(
            f"Image has {pixels:,} pixels; the configured limit is {max_pixels:,}."
        )

    notes: tuple[str, ...] = ()
    if extension in LOSSY_EXTENSIONS:
        notes = (
            f"{extension} may be lossy-compressed: heights can contain compression "
            "artefacts. Prefer 16-bit PNG or TIFF for height maps.",
        )
    return heightfield_from_array(
        array,
        description=file_path.name,
        path=str(file_path),
        file_format=extension.lstrip("."),
        lossy_format=extension in LOSSY_EXTENSIONS,
        sha256=digest,
        extra_notes=notes,
    )


def read_image_file(file_path: Path) -> np.ndarray:
    """Decode a picture file to an array without changing bit depth or channel count."""
    buffer = np.fromfile(file_path, dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise HeightMapLoadError(f"Cannot decode {file_path.name}: {exc}") from exc
    if image is None:
        raise HeightMapLoadError(
            f"Cannot decode {file_path.name}: the file is corrupted or not a supported image."
        )
    return image


def _read_npy(file_path: Path) -> np.ndarray:
    try:
        array = np.load(file_path, allow_pickle=False)
    except (ValueError, EOFError) as exc:
        raise HeightMapLoadError(f"Cannot read {file_path.name}: {exc}") from exc
    if not isinstance(array, np.ndarray):
        raise HeightMapLoadError(f"{file_path.name} does not contain a single array.")
    return array


def save_height_map(
    path: str | os.PathLike[str],
    normalized: np.ndarray,
    *,
    bit_depth: int = 16,
) -> Path:
    """Write normalized heights (``0..1``) to a lossless file.

    ``bit_depth`` 16 writes unsigned 16-bit PNG/TIFF; 32 writes float32 TIFF/NPY.
    Lossy formats are refused: intermediate height data must never pass through JPEG.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension not in LOSSLESS_OUTPUT_EXTENSIONS:
        raise ExportError(
            f"'{extension}' is not a lossless height map format. Use .png, .tif or .npy."
        )
    data = np.asarray(normalized)
    if data.ndim != 2:
        raise ExportError("Height map data must be 2-D.")
    if not bool(np.isfinite(data).all()):
        raise ExportError("Height map data contains NaN or infinite values.")

    if bit_depth == 16:
        if extension == ".npy":
            raise ExportError("Use bit_depth=32 for .npy output.")
        clipped = np.clip(data.astype(np.float64), 0.0, 1.0)
        payload = np.rint(clipped * 65535.0).astype(np.uint16)
    elif bit_depth == 32:
        if extension == ".png":
            raise ExportError("PNG cannot store 32-bit float samples. Use .tif or .npy.")
        payload = data.astype(np.float32)
    else:
        raise ExportError(f"Unsupported bit depth {bit_depth}; use 16 or 32.")

    temporary = file_path.with_name(file_path.name + ".partial")
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if extension == ".npy":
            with open(temporary, "wb") as handle:
                np.save(handle, payload, allow_pickle=False)
        else:
            ok, encoded = cv2.imencode(extension, payload)
            if not ok:
                raise ExportError(f"Encoding {file_path.name} failed.")
            encoded.tofile(temporary)
        os.replace(temporary, file_path)
    except (OSError, cv2.error) as exc:
        raise ExportError(f"Cannot write {file_path}: {exc}") from exc
    finally:
        if temporary.exists():
            temporary.unlink()
    return file_path
