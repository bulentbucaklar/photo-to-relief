"""Plain-data (JSON-compatible) conversion for configuration dataclasses.

Rules that keep saved files readable by later versions:

* unknown keys are ignored (a newer version may have added a field);
* missing keys take the dataclass default (an older file lacks newer fields);
* enums are stored by value, never by Python name or pickle.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np

from photo_to_relief.core.errors import SettingsError

T = TypeVar("T")


def to_plain(obj: Any) -> Any:
    """Convert dataclasses, enums, paths and numpy scalars to JSON-compatible data."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, (list, tuple)):
        return [to_plain(item) for item in obj]
    if isinstance(obj, Mapping):
        return {str(key): to_plain(value) for key, value in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def from_plain(cls: type[T], data: Any) -> T:
    """Build dataclass ``cls`` from plain data produced by :func:`to_plain`."""
    if not isinstance(data, Mapping):
        raise SettingsError(f"Expected an object for {cls.__name__}, got {type(data).__name__}.")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for field in dataclasses.fields(cls):  # type: ignore[arg-type]
        if field.name in data:
            try:
                kwargs[field.name] = _coerce(hints[field.name], data[field.name])
            except (TypeError, ValueError) as exc:
                raise SettingsError(
                    f"Invalid value for {cls.__name__}.{field.name}: {data[field.name]!r} ({exc})"
                ) from exc
    return cls(**kwargs)


def _coerce(annotation: Any, value: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        members = get_args(annotation)
        if value is None:
            if type(None) in members:
                return None
            raise TypeError("null is not allowed")
        for member in members:
            if member is not type(None):
                return _coerce(member, value)
    if isinstance(annotation, type):
        if issubclass(annotation, Enum):
            return annotation(value)
        if dataclasses.is_dataclass(annotation):
            return from_plain(annotation, value)
        if annotation is bool:
            if not isinstance(value, bool):
                raise TypeError("expected true or false")
            return value
        if annotation is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("expected a number")
            return float(value)
        if annotation is int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError("expected an integer")
            return int(value)
        if annotation is str:
            if not isinstance(value, str):
                raise TypeError("expected text")
            return value
    if origin is tuple:
        members = get_args(annotation)
        if len(members) == 2 and members[1] is Ellipsis:
            return tuple(_coerce(members[0], item) for item in value)
        return tuple(_coerce(member, item) for member, item in zip(members, value, strict=True))
    if origin is list:
        (member,) = get_args(annotation)
        return [_coerce(member, item) for item in value]
    return value
