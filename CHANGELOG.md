# Changelog

## 0.1.0

First release.

- `photo-to-relief photo`: photograph of a relief -> verified watertight STL, 16-bit height map,
  comparison picture and report. Perspective removal from four corners, round and arched panels,
  masks for objects in front of the panel or background showing through,
  depth model + shading detail or shading only, frameless clean edge, finishing-tool reach.
- `photo-to-relief build`: height map -> validated solid -> verified STL.
- `photo-to-relief inspect`, `models`, `demo`.
- Small Python API: `photo_relief`, `relief_to_stl`, `load_picture`, `load_depth_estimator`.
