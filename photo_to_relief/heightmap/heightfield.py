"""The in-memory height map.

A :class:`HeightField` holds one ``float32`` sample per pixel. Integer sources are
divided by their type maximum (255 or 65535); ``float32`` separates all 65536 levels
of a 16-bit source, so 16-bit data is never reduced to 8 bits. The array is read-only:
every processing step returns a new array and the loaded data stays recoverable.

Row 0 is the top of the image. Geometry code maps it to the largest Y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from photo_to_relief.core.errors import HeightMapLoadError

_INTEGER_SCALE: dict[str, float] = {"uint8": 255.0, "uint16": 65535.0}
_FLOAT_KINDS = ("float16", "float32", "float64")


@dataclass(frozen=True)
class SourceInfo:
    """Where a height field came from. Stored in reports."""

    description: str
    path: str | None = None
    file_format: str | None = None
    #: numpy dtype name of the decoded source samples, e.g. ``uint16``.
    dtype: str = "float32"
    bit_depth: int = 32
    channels: int = 1
    width_px: int = 0
    height_px: int = 0
    #: True when the container format may have discarded information (JPEG, WEBP).
    lossy_format: bool = False
    sha256: str | None = None


@dataclass(frozen=True, eq=False)
class HeightField:
    """Height samples plus the value range that maps to normalized height 0..1."""

    #: ``float32`` array of shape ``(rows, cols)``, read-only.
    data: np.ndarray
    #: Sample values that correspond to normalized height 0 and 1.
    nominal_range: tuple[float, float]
    source: SourceInfo
    #: Things the user should know about how the data was interpreted.
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.data.ndim != 2 or self.data.dtype != np.float32:
            raise ValueError("HeightField.data must be a 2-D float32 array.")
        if self.data.flags.writeable:
            raise ValueError("HeightField.data must be read-only.")

    @property
    def rows(self) -> int:
        return int(self.data.shape[0])

    @property
    def cols(self) -> int:
        return int(self.data.shape[1])

    @property
    def aspect_ratio(self) -> float:
        """Image width divided by image height, in pixels."""
        return self.cols / self.rows

    def normalized(self) -> np.ndarray:
        """Return heights scaled to ``[0, 1]`` as ``float32``.

        When the nominal range already is ``(0, 1)`` the stored array itself is
        returned (read-only, no copy).
        """
        low, high = self.nominal_range
        if low == 0.0 and high == 1.0:
            return self.data
        if high <= low:
            result = np.zeros(self.data.shape, dtype=np.float32)
        else:
            scaled = (self.data.astype(np.float64) - low) / (high - low)
            result = np.clip(scaled, 0.0, 1.0).astype(np.float32)
        result.setflags(write=False)
        return result


def heightfield_from_array(
    array: np.ndarray,
    *,
    description: str = "array",
    path: str | None = None,
    file_format: str | None = None,
    lossy_format: bool = False,
    sha256: str | None = None,
    extra_notes: tuple[str, ...] = (),
) -> HeightField:
    """Build a :class:`HeightField` from decoded samples.

    Accepts ``uint8``/``uint16`` (scaled by the type maximum) and floating-point
    arrays, with shape ``(rows, cols)`` or ``(rows, cols, channels)`` in BGR(A) order
    as decoded by OpenCV. Raises :class:`HeightMapLoadError` for anything else.
    """
    notes: list[str] = list(extra_notes)
    if not isinstance(array, np.ndarray):
        raise HeightMapLoadError("Height data must be a numeric array.")
    if array.ndim not in (2, 3):
        raise HeightMapLoadError(
            f"Height data must be 2-D (or 3-D with colour channels), got {array.ndim}-D."
        )
    dtype_name = array.dtype.name
    if dtype_name not in _INTEGER_SCALE and dtype_name not in _FLOAT_KINDS:
        raise HeightMapLoadError(
            f"Unsupported sample type '{dtype_name}'. Supported: 8-bit and 16-bit unsigned "
            "integers, and floating point."
        )
    rows, cols = int(array.shape[0]), int(array.shape[1])
    if rows < 2 or cols < 2:
        raise HeightMapLoadError(
            f"A height map needs at least 2 x 2 samples, got {cols} x {rows}."
        )
    channels = 1 if array.ndim == 2 else int(array.shape[2])
    is_integer = dtype_name in _INTEGER_SCALE

    samples = _reduce_channels(array, notes) if array.ndim == 3 else array

    if is_integer:
        scale = _INTEGER_SCALE[dtype_name]
        if samples.dtype == array.dtype:
            data = samples.astype(np.float32)
            data /= np.float32(scale)
        else:  # luminance of a colour image, computed in float64 on integer values
            data = (samples / scale).astype(np.float32)
        nominal = (0.0, 1.0)
    else:
        if not bool(np.isfinite(samples).all()):
            raise HeightMapLoadError("Height data contains NaN or infinite values.")
        if dtype_name == "float64":
            notes.append("64-bit float samples are stored as 32-bit float.")
        data = np.array(samples, dtype=np.float32, order="C", copy=True)
        low, high = float(data.min()), float(data.max())
        if low >= 0.0 and high <= 1.0:
            nominal = (0.0, 1.0)
        elif high > low:
            nominal = (low, high)
            notes.append(
                f"Floating-point values span {low:g}..{high:g}; that range is mapped to "
                "normalized height 0..1."
            )
        else:
            nominal = (low, low)
            notes.append(
                f"All samples equal {low:g}, outside 0..1; treated as normalized height 0."
            )

    data = np.ascontiguousarray(data)
    data.setflags(write=False)
    source = SourceInfo(
        description=description,
        path=path,
        file_format=file_format,
        dtype=dtype_name,
        bit_depth=array.dtype.itemsize * 8,
        channels=channels,
        width_px=cols,
        height_px=rows,
        lossy_format=lossy_format,
        sha256=sha256,
    )
    return HeightField(data=data, nominal_range=nominal, source=source, notes=tuple(notes))


def _reduce_channels(array: np.ndarray, notes: list[str]) -> np.ndarray:
    """Collapse BGR(A) samples to one channel.

    Identical colour channels are taken as they are (exact). Differing channels are
    combined with Rec. 709 luma weights in float64 and the caller is told.
    """
    channels = array.shape[2]
    if channels == 1:
        return array[:, :, 0]
    if channels == 2:  # grey + alpha
        colour, alpha = array[:, :, :1], array[:, :, 1]
    elif channels == 3:
        colour, alpha = array, None
    elif channels == 4:
        colour, alpha = array[:, :, :3], array[:, :, 3]
    else:
        raise HeightMapLoadError(f"Unsupported number of channels: {channels}.")

    if alpha is not None:
        opaque = np.iinfo(array.dtype).max if array.dtype.kind == "u" else 1.0
        if bool((alpha != opaque).any()):
            notes.append("The alpha channel contains transparency; it was ignored.")

    if colour.shape[2] == 1:
        return colour[:, :, 0]
    blue, green, red = colour[:, :, 0], colour[:, :, 1], colour[:, :, 2]
    if np.array_equal(blue, green) and np.array_equal(green, red):
        return blue
    notes.append(
        "Colour image converted to height with Rec. 709 luma "
        "(0.2126 R + 0.7152 G + 0.0722 B)."
    )
    luma = red.astype(np.float64) * 0.2126
    luma += green.astype(np.float64) * 0.7152
    luma += blue.astype(np.float64) * 0.0722
    return luma
