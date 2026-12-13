"""The small Python API: everything a script needs, importable from the package root."""

from __future__ import annotations

import subprocess
import sys

import cv2
import pytest
from photo_scenes import BlurredTruth, relief_scene
from support import random_heights

import photo_to_relief
from photo_to_relief.core.errors import ExportError
from photo_to_relief.exporters.stl_reader import read_stl, weld_triangles
from photo_to_relief.mesh.validation import validate_mesh

PUBLIC = ["photo_relief", "PhotoRegion", "PhotoReliefParameters", "PanelShape", "ShapeSource", "load_picture",
          "load_depth_estimator", "relief_to_stl", "PhotoToReliefError", "__version__"]


@pytest.mark.parametrize("name", PUBLIC)
def test_public_names_are_importable(name):
    assert getattr(photo_to_relief, name) is not None
    assert name in photo_to_relief.__all__


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = photo_to_relief.no_such_thing


def test_using_the_api_loads_no_ai_framework():
    code = ("import sys, photo_to_relief as p; p.photo_relief; p.relief_to_stl; p.load_depth_estimator; "
            "print(','.join(m for m in ('torch', 'transformers') if m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == ""


def test_relief_to_stl_writes_a_valid_solid(tmp_path):
    heights = random_heights(40, 60).astype(float)
    heights[0, 0], heights[-1, -1] = 0, 65535  # the full range, so the top reaches the stock face
    heights /= 65535.0
    report = photo_to_relief.relief_to_stl(heights, width_mm=90.0, relief_height_mm=8.0,
                                           out_path=tmp_path / "r.stl", thickness_mm=30.0)
    assert report.verified
    check = validate_mesh(weld_triangles(read_stl(tmp_path / "r.stl").triangles))
    assert check.is_valid and check.dimensions == (90.0, 60.0, 30.0)


def test_relief_to_stl_refuses_a_relief_deeper_than_the_block(tmp_path):
    with pytest.raises(photo_to_relief.PhotoToReliefError):
        photo_to_relief.relief_to_stl(random_heights(10, 10) / 65535.0, width_mm=50.0, relief_height_mm=40.0,
                                      out_path=tmp_path / "r.stl", thickness_mm=36.0)
    assert not (tmp_path / "r.stl").exists()


def test_photo_to_stl_in_a_few_lines(tmp_path):
    height, picture = relief_scene()
    path = tmp_path / "photo.png"
    cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1].tofile(path)

    rgb, _ = photo_to_relief.load_picture(path)
    rows, cols = rgb.shape[:2]
    region = photo_to_relief.PhotoRegion(corners=((0, 0), (cols, 0), (cols, rows), (0, rows)))
    params = photo_to_relief.PhotoReliefParameters(width_mm=120.0, height_mm=160.0, relief_depth_mm=15.0)
    result = photo_to_relief.photo_relief(rgb, region, params, BlurredTruth(height))
    report = photo_to_relief.relief_to_stl(result.heightfield, width_mm=120.0, height_mm=160.0,
                                           relief_height_mm=result.relief_height_mm, out_path=tmp_path / "p.stl")
    assert report.verified
    assert validate_mesh(weld_triangles(read_stl(tmp_path / "p.stl").triangles)).is_valid


def test_export_error_is_a_package_error():
    assert issubclass(ExportError, photo_to_relief.PhotoToReliefError)
