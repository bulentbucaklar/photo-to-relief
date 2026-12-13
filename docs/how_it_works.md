# How it works

A photograph of a relief shows light and shade, not height. photo-to-relief turns it into a height
map in six steps and then builds a solid from the height map by plain arithmetic.

## 1. The panel, seen head-on

The four marked corners (or the ellipse of a round panel) are mapped to a rectangle of the panel's
proportions with one perspective transform. Masks (`--mask`, or `PhotoRegion.masks` in Python) are filled
from their surroundings first: each masked pixel starts from the nearest unmasked one and is then
smoothed from coarse to fine, so large holes and holes at the picture edge fill evenly (`photo/rectify.py`).

## 2. Overall shape: the depth model

Depth Anything V2 Small estimates which parts are nearer. Its answer is averaged over several
shifted copies of the picture, which removes the faint ripple of its 14-pixel patch grid, and a
coarse and a fine pass are blended (`ai/depth_estimation.py`). This answer is used for the overall
shape only. With `--method shading` the model is not used at all.

## 3. The ground plane

Depth models see a flat panel photographed at an angle as tilted, and often as a shallow bowl or
dome. A low-order polynomial surface is fitted to the background, robustly, and removed
(`--ground-order`, `photo/shading.py: remove_trend`). The shape is then normalized.

## 4. Fine detail from the shading

Small forms are read from the picture's brightness: the light direction is measured, the brightness
is integrated along it, and the result is calibrated against the depth estimate so it only adds
what agrees with it (`shading_detail`). If the shading disagrees with the estimate, no detail is
taken and the report says so. `--local-contrast` then gives every part of the panel its share of the
cut depth, and `--clean` removes grain from plain areas and smooths lines along their own direction.

## 5. The output grid

The surface is resampled to millimetres at the chosen spacing (default: tool diameter / 8, at most
1 mm) and smoothed by about a quarter of the tool radius, so the enlarged photo pixels leave no facets.

## 6. Edge and tool

- **Frameless clean edge:** the outline ends in a flat land (`--edge-land`), and the relief eases into
  it over `--edge-blend`, at the typical level found near the outline. Corners stay smooth.
- **Tool reach:** the finishing tool's own shape is run over the surface, and every pit or groove it
  cannot enter is filled up to where it can (never the other way round: nothing the picture shows is
  cut away). What remains is what the machine can actually cut; the report gives the largest
  remainder against the tolerance.

## The solid

The height map (1 = stock face, 0 = deepest cut) becomes the top of a block: the top surface is a
regular triangle grid on the height samples, the walls and the flat back close it. The mesh is
validated (closed, manifold, consistent normals, no degenerate triangles), written as binary STL in
millimetres, read back and checked again. Material limits (deepest cut, material left under it)
are reported, not silently fixed.

## Principle

AI never writes geometry. The depth model gives one input of step 3; everything after it is
deterministic, so the same picture and settings always give the same STL.
