"""Exception hierarchy.

Every failure the user can cause or must be told about derives from
:class:`PhotoToReliefError`, so callers can separate expected failures (bad file,
impossible parameters, cancelled job) from programming errors.
"""

from __future__ import annotations


class PhotoToReliefError(Exception):
    """Base class for all expected application errors."""


class InvalidInputError(PhotoToReliefError):
    """The supplied file or data cannot be used."""


class HeightMapLoadError(InvalidInputError):
    """A height map file is missing, unsupported, corrupted or out of limits."""


class ParameterError(InvalidInputError):
    """A parameter value or a combination of parameters is not physically meaningful."""


class GeometryError(PhotoToReliefError):
    """Geometry could not be generated without violating an invariant."""


class ResourceLimitError(PhotoToReliefError):
    """The requested operation exceeds a configured memory or size limit.

    Raised instead of silently reducing resolution or quality.
    """


class ExportError(PhotoToReliefError):
    """A file could not be written or the written file failed verification."""



class SettingsError(InvalidInputError):
    """Stored settings are malformed or were written by an incompatible version."""


class OperationCancelled(PhotoToReliefError):
    """The user cancelled a running operation. Not an error condition."""
