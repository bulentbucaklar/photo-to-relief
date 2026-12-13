"""Registry of AI models with their licences.

Code licence and weight licence are recorded separately, with the page they were
read from and the date. A model whose weights do not allow commercial use is listed
(so the reason is visible) but cannot be selected: :func:`get_model` refuses it.
"""

from __future__ import annotations

from dataclasses import dataclass

from photo_to_relief.core.errors import PhotoToReliefError


class ModelLicenseError(PhotoToReliefError):
    """The model's licence does not allow its use in this product."""


@dataclass(frozen=True)
class DepthModelSpec:
    key: str
    name: str
    #: Hugging Face repository in the format the ``transformers`` library loads.
    repository: str
    code_license: str
    weights_license: str
    commercial_use: bool
    #: Primary page the weight licence was read from, and when.
    license_source: str
    verified_on: str
    parameters_millions: float
    #: The only files fetched. Weights are safetensors: loading executes no code.
    files: tuple[str, ...] = ("config.json", "preprocessor_config.json", "model.safetensors")


REGISTRY: dict[str, DepthModelSpec] = {
    spec.key: spec
    for spec in (
        DepthModelSpec(
            key="depth-anything-v2-small",
            name="Depth Anything V2 Small",
            repository="depth-anything/Depth-Anything-V2-Small-hf",
            code_license="Apache-2.0",
            weights_license="Apache-2.0",
            commercial_use=True,
            license_source="https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf",
            verified_on="2026-11-24",
            parameters_millions=24.8,
        ),
        DepthModelSpec(
            key="depth-anything-v2-base",
            name="Depth Anything V2 Base",
            repository="depth-anything/Depth-Anything-V2-Base-hf",
            code_license="Apache-2.0",
            weights_license="CC-BY-NC-4.0",
            commercial_use=False,
            license_source="https://huggingface.co/depth-anything/Depth-Anything-V2-Base",
            verified_on="2026-11-23",
            parameters_millions=97.5,
        ),
        DepthModelSpec(
            key="depth-anything-v2-large",
            name="Depth Anything V2 Large",
            repository="depth-anything/Depth-Anything-V2-Large-hf",
            code_license="Apache-2.0",
            weights_license="CC-BY-NC-4.0",
            commercial_use=False,
            license_source="https://huggingface.co/depth-anything/Depth-Anything-V2-Large",
            verified_on="2026-11-23",
            parameters_millions=335.3,
        ),
    )
}

DEFAULT_DEPTH_MODEL = "depth-anything-v2-small"


def get_model(key: str) -> DepthModelSpec:
    """Return a model that may be used commercially, or raise."""
    spec = REGISTRY.get(key)
    if spec is None:
        raise PhotoToReliefError(f"Unknown model '{key}'. Known models: {', '.join(sorted(REGISTRY))}.")
    if not spec.commercial_use:
        raise ModelLicenseError(
            f"{spec.name} cannot be used: its weights are licensed {spec.weights_license}, which does "
            f"not allow commercial use ({spec.license_source}).")
    return spec
