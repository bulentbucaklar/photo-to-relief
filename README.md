# photo-to-relief

Turn a photograph of a carved relief into a clean, watertight STL you can machine on a 3-axis CNC router.

![A photograph of a relief next to the surface generated from it](docs/images/before_after.png)

```text
photo-to-relief photo panel.jpg --width 600
```

<p align="center"><img src="docs/images/demo.gif" alt="The photograph, then the generated relief under a moving light" width="293"></p>

One command gives you:

- **`relief.stl`**: a closed solid (the relief cut into the top of a block), reopened and verified after writing
- **`heightmap_16bit.png`**: the relief as a 16-bit height map, for any CAM program that takes height maps
- **`comparison.png`**: the photograph next to the generated surface, so you can judge the result at a glance
- **`report.txt`**: panel size, deepest cut, whether your finishing tool reaches the whole surface, mesh checks

All lengths are millimetres.

## What it does

A photograph shows light and shade, not height. photo-to-relief reads the overall shape with a depth
estimation model ([Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf),
Apache-2.0), takes the fine detail from the picture's shading, and then makes the surface machinable:

- removes the perspective of the photo (mark the four corners of the panel)
- removes the tilt or bowl that depth models add to a flat panel
- gives every part of the panel its share of the cut depth
- cleans grain and noise off the surface, smoothing lines along their own direction
- eases the relief into a flat, clean edge (no frame needed)
- fills every spot your finishing tool cannot reach, so the STL is what the machine will actually cut

The AI only estimates depth. Everything after it is deterministic geometry: the same picture and
settings always give the same STL. See [how it works](docs/how_it_works.md).

## Install

Python 3.11 or newer.

```text
pip install "photo-to-relief[ai] @ git+https://github.com/bulentbucaklar/photo-to-relief"
photo-to-relief models --download
```

The second line downloads the depth model once (about 100 MB, Apache-2.0). Nothing is downloaded
without you asking.

**NVIDIA GPU (optional, much faster):** the default PyTorch on Windows runs on the CPU. For CUDA,
install PyTorch from its own index first, for example:

```text
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Without `[ai]` everything except the depth model works: height maps to STL, `--method shading`,
and the checks.

Check the installation without any download:

```text
photo-to-relief demo
```

## Quick start

```text
# The whole picture is the panel, 600 mm wide; height follows the picture's proportions
photo-to-relief photo panel.jpg --width 600

# Mark the panel in a photo taken at an angle (pixels: top left, top right, bottom right, bottom left)
photo-to-relief photo wall.jpg --width 800 --corners "412,190;1630,240;1590,1720;380,1650"

# A round panel
photo-to-relief photo rosette.jpg --width 500 --height 500 --shape round --ellipse "960,540,420,415"

# Shallower cut, finer tool, look at the result before writing the STL
photo-to-relief photo panel.jpg --width 600 --depth 12 --tool 3 --preview

# Background showing through a broken corner: outline it, it is filled from the stone around it
photo-to-relief photo broken.jpg --width 600 --corners "200,100;1560,100;1560,1770;200,1770" --mask "1100,92;1755,0;1755,2000;1575,2000;1575,720"
```

Results go to a folder next to the picture (`panel_relief/`), or to `--out FOLDER`.

Corner coordinates are pixel positions in the picture; any image viewer that shows the mouse position
gives them. Stay a little inside a frame, or use `--inset 0.03` to drop 3 % along every side.

## Settings

| Flag | Default | Meaning |
|---|---|---|
| `--width` | required | finished panel width, mm |
| `--height` | from the marked area | finished panel height, mm |
| `--depth` | 20 | deepest cut below the stock face, mm |
| `--thickness` | 36 | block thickness, mm |
| `--tool` / `--tool-type` | 6 / ball | finishing tool diameter (mm) and type (`ball`, `flat`) |
| `--shape` | rectangle | `rectangle`, `round` (circle or oval), `arch` |
| `--corners` / `--ellipse` | whole picture | where the panel is in the picture |
| `--mask` | none | outline (`x,y;x,y;x,y;...`) of something in front of the panel or of background showing through; filled from its surroundings; repeat for several |
| `--method` | depth | `shading` reads everything from light and shade (best for flat wave or line panels, which depth models bend into a bowl) |
| `--detail` | 1.0 | how much fine detail from the shading is added (0 = none) |
| `--local-contrast` | 1.0 | 0 keeps the estimated heights, 1 gives every area its share of the depth |
| `--clean` | 1.0 | surface cleaning: 0 off, 1 normal, 2 strong |
| `--gamma` | 1.0 | below 1 lifts the low areas, above 1 flattens them |
| `--edge-land` / `--edge-blend` | 5 / 35 | flat band along the outline and the width the relief eases in over, mm |
| `--pitch` | tool / 8, max 1 | height sample spacing, mm |
| `--preview` | off | pictures and height map only, no STL |
| `--device` | auto | `cuda` or `cpu` |

`photo-to-relief photo --help` lists everything.

## Examples

Public-domain photographs from The Metropolitan Museum of Art's Open Access collection; the exact
commands are in [examples/README.md](examples/README.md).

![Carved wood panel, 8th-9th century](docs/images/before_after_wood.png)

![Relief of a horseman, 13th century](docs/images/before_after_horse.png)

## Other commands

```text
photo-to-relief build heightmap.png --width 300 --relief-height 12 --out relief.stl   # height map -> STL
photo-to-relief inspect relief.stl                                                      # check any STL
photo-to-relief models                                                                  # models and licences
```

## Python

```python
import photo_to_relief as ptr

rgb, _ = ptr.load_picture("panel.jpg")
h, w = rgb.shape[:2]
region = ptr.PhotoRegion(corners=((0, 0), (w, 0), (w, h), (0, h)))
params = ptr.PhotoReliefParameters(width_mm=600, height_mm=600 * h / w, relief_depth_mm=20)
result = ptr.photo_relief(rgb, region, params, ptr.load_depth_estimator())
ptr.relief_to_stl(result.heightfield, width_mm=600, height_mm=600 * h / w,
                  relief_height_mm=result.relief_height_mm, out_path="panel.stl")
```

## Good to know

- **A watertight STL is not a guarantee that it machines well on your machine.** Read `report.txt`
  (tool reach, material limits) and look at `comparison.png` before you cut.
- Sharp, evenly lit photos taken square-on give the best results. Strong cast shadows read as depth.
- The detail can never be finer than one pixel of the photo on the panel; the report tells you that size.
- The STL is a solid block with the relief on top: stock face at the top, flat back at Z = 0.

## Licence

Copyright (C) 2026 bulentbucaklar. GPL-3.0-or-later, see [LICENSE](LICENSE). Third-party components and the depth model's licence:
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Example photographs: see [examples](examples/README.md).

## Contributing

Bug reports, bad results (with the photo, if you can share it) and pull requests are welcome.
See [CONTRIBUTING.md](CONTRIBUTING.md).
