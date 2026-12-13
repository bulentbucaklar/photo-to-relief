"""Where model files live and how they get there.

Model weights are data, kept outside the application code: in the folder named by
the ``PHOTO_TO_RELIEF_MODELS`` environment variable, else ``models/`` next to the
source tree during development, else the user's data directory. Nothing is
downloaded implicitly; :func:`download_model` is called only on an explicit request.
"""

from __future__ import annotations

import os
from pathlib import Path

from photo_to_relief.ai.model_registry import DepthModelSpec
from photo_to_relief.core.errors import PhotoToReliefError
from photo_to_relief.core.logging_setup import get_logger, user_data_dir

log = get_logger(__name__)
MODELS_VARIABLE = "PHOTO_TO_RELIEF_MODELS"


def models_root() -> Path:
    override = os.environ.get(MODELS_VARIABLE)
    if override:
        return Path(override)
    development = Path(__file__).resolve().parents[2] / "models"
    if development.is_dir():
        return development
    return user_data_dir() / "models"


def model_directory(spec: DepthModelSpec) -> Path:
    return models_root() / spec.key


def is_installed(spec: DepthModelSpec) -> bool:
    directory = model_directory(spec)
    return all((directory / name).is_file() for name in spec.files)


def download_model(spec: DepthModelSpec) -> Path:
    """Fetch the model's files from its repository. Network access happens only here."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise PhotoToReliefError("Downloading models needs the 'huggingface_hub' package.") from exc
    directory = model_directory(spec)
    directory.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s from %s (%s weights)", spec.name, spec.repository, spec.weights_license)
    try:
        snapshot_download(spec.repository, local_dir=str(directory), allow_patterns=list(spec.files))
    except Exception as exc:  # noqa: BLE001 - network and hub errors come in many types
        raise PhotoToReliefError(f"Could not download {spec.name}: {exc}") from exc
    if not is_installed(spec):
        raise PhotoToReliefError(f"{spec.name} is incomplete after download: {directory}")
    return directory
