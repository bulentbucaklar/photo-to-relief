# Third-party licences

photo-to-relief is licensed GPL-3.0-or-later. It depends on the following packages, which are
installed separately by pip and keep their own licences. All are compatible with the GPL-3.0.

## Required

| Package | Licence |
|---|---|
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| OpenCV (`opencv-python-headless`) | Apache-2.0 (bundled codecs carry their own permissive notices) |

## Optional: depth model (`pip install photo-to-relief[ai]`)

| Package | Licence |
|---|---|
| PyTorch | BSD-3-Clause |
| transformers | Apache-2.0 |
| huggingface_hub | Apache-2.0 |

## Depth model

| Model | Code | Weights | Used |
|---|---|---|---|
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Apache-2.0 | Apache-2.0 | yes (default, the only one allowed) |
| Depth Anything V2 Base / Large | Apache-2.0 | CC-BY-NC-4.0 | no: listed by `photo-to-relief models`, refused because the weights do not allow commercial use |

The weights are downloaded on request (`photo-to-relief models --download`) from the Hugging Face
repository above and are never part of this repository. Depth Anything V2: Yang et al., 2024,
[github.com/DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2).

## Development only

| Package | Licence |
|---|---|
| pytest | MIT |
| trimesh | MIT |
| Ruff | MIT |
