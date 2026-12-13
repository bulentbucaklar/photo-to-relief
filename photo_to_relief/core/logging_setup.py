"""Application logging: rotating file in the user data directory plus console."""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "photo_to_relief"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


#: Environment variable that relocates the data directory (portable installs, test runs).
DATA_DIR_VARIABLE = "PHOTO_TO_RELIEF_DATA_DIR"


def user_data_dir() -> Path:
    """Per-user directory for logs and settings (never the installation directory)."""
    override = os.environ.get(DATA_DIR_VARIABLE)
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "photo-to-relief"


def configure_logging(
    level: int = logging.INFO,
    *,
    log_dir: Path | None = None,
    console: bool = True,
) -> logging.Logger:
    """Configure the ``photo_to_relief`` logger once and return it.

    A failure to create the log file is reported on the console and does not stop
    the application.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if getattr(logger, "_relief_configured", False):
        return logger

    formatter = logging.Formatter(_FORMAT)
    # Started without a console (pythonw, desktop shortcut) there is no stderr to write to.
    if console and sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    directory = log_dir if log_dir is not None else user_data_dir() / "logs"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            directory / "photo_to_relief.log",
            maxBytes=2_000_000,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Log file unavailable (%s); logging to console only.", exc)

    logger.propagate = False
    logger._relief_configured = True  # type: ignore[attr-defined]
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child of the application logger, e.g. ``get_logger(__name__)``."""
    suffix = name.removeprefix(LOGGER_NAME).lstrip(".")
    return logging.getLogger(f"{LOGGER_NAME}.{suffix}" if suffix else LOGGER_NAME)
