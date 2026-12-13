"""The height map commands (build, inspect, demo, models), as a user would run them.

Import a 16-bit height map -> set exact physical dimensions -> generate a closed
relief solid -> validate the mesh -> export a dimensionally accurate STL -> reopen
and verify the exported STL.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from support import png_header, random_heights, write_image

from photo_to_relief import __version__
from photo_to_relief.cli import EXIT_INPUT, EXIT_LIMITS, EXIT_OK, main, synthetic_height_map
from photo_to_relief.exporters.stl_reader import read_stl, weld_triangles
from photo_to_relief.mesh.validation import validate_mesh


def test_build_pipeline(tmp_path, capsys):
    heights = random_heights(120, 180)
    heights[0, 0], heights[-1, -1] = 0, 65535  # use the full range so the top reaches 36 mm
    source = write_image(tmp_path / "map16.png", heights)
    assert png_header(source)[2] == 16
    stl = tmp_path / "out" / "relief.stl"
    report_path = tmp_path / "out" / "report.json"

    code = main(["build", str(source), "--out", str(stl), "--width", "300", "--mode", "solid",
                 "--relief-height", "12", "--total-thickness", "36", "--report", str(report_path), "--quiet"])

    assert code == EXIT_OK
    printed = capsys.readouterr().out
    assert "1. Mesh validity: VALID" in printed
    assert "Export verification (full): PASSED" in printed
    assert "unit: millimetres" in printed

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["inspection"]["source"]["bit_depth"] == 16
    assert report["inspection"]["mesh"]["watertight"] is True
    assert report["inspection"]["mesh"]["manifold"] is True
    assert report["export"]["verified"] is True
    assert report["export"]["verification"]["dimensions_read_mm"] == [300.0, 200.0, 36.0]

    # Reopen the file independently of the pipeline.
    reopened = weld_triangles(read_stl(stl).triangles)
    check = validate_mesh(reopened)
    assert check.is_valid and check.is_watertight
    assert check.dimensions == (300.0, 200.0, 36.0)


def test_demo_command(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--size", "96"]) == EXIT_OK
    assert (tmp_path / "demo_relief.stl").is_file()
    assert png_header(tmp_path / "demo_heightmap_16bit.png")[2] == 16
    assert "PASSED" in capsys.readouterr().out


def test_synthetic_demo_map_is_deterministic_and_normalised():
    first, second = synthetic_height_map(64), synthetic_height_map(64)
    assert np.array_equal(first, second)
    assert first.min() == 0.0 and first.max() == 1.0


def test_inspect_stl_command(tmp_path, capsys):
    source = write_image(tmp_path / "m.png", random_heights(20, 20))
    stl = tmp_path / "m.stl"
    assert main(["build", str(source), "--out", str(stl), "--width", "80", "--quiet"]) == EXIT_OK
    capsys.readouterr()
    assert main(["inspect", str(stl)]) == EXIT_OK
    assert "Mesh validity: VALID" in capsys.readouterr().out


def test_errors_give_exit_codes_not_tracebacks(tmp_path, capsys):
    assert main(["build", str(tmp_path / "missing.png"), "--out", str(tmp_path / "x.stl"), "--width", "10"]) == EXIT_INPUT
    assert "not found" in capsys.readouterr().err
    source = write_image(tmp_path / "m.png", random_heights(10, 10))
    assert main(["build", str(source), "--out", str(tmp_path / "x.stl"), "--width", "-5"]) == EXIT_INPUT
    assert "width_mm" in capsys.readouterr().err
    assert not (tmp_path / "x.stl").exists()


def test_strict_mode_fails_on_material_limits(tmp_path, capsys):
    source = write_image(tmp_path / "m.png", random_heights(10, 10))
    arguments = ["build", str(source), "--out", str(tmp_path / "deep.stl"), "--width", "50",
                 "--mode", "negative", "--max-cut-depth", "33", "--quiet"]
    assert main(arguments) == EXIT_OK, "limits are reported, export is not blocked"
    assert "MATERIAL LIMITS VIOLATED" in capsys.readouterr().out
    assert main([*arguments, "--strict"]) == EXIT_LIMITS


def test_inspect_rejects_a_damaged_stl(tmp_path, capsys):
    source = write_image(tmp_path / "m.png", random_heights(20, 20))
    stl = tmp_path / "m.stl"
    assert main(["build", str(source), "--out", str(stl), "--width", "80", "--quiet"]) == EXIT_OK
    damaged = tmp_path / "damaged.stl"
    raw = stl.read_bytes()
    damaged.write_bytes(raw[: 84 + 50 * 7])  # header claims more triangles than the file holds
    capsys.readouterr()
    assert main(["inspect", str(damaged)]) != EXIT_OK


def test_models_lists_the_licences(capsys):
    assert main(["models"]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "depth-anything-v2-small" in printed and "Apache-2.0" in printed
    assert printed.count("NOT usable (non-commercial weights)") == 2


def test_demo_needs_no_ai_framework(tmp_path):
    code = ("import sys; from photo_to_relief.cli import main; "
            f"assert main(['demo', '--out', r'{tmp_path}', '--size', '64']) == 0; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_version_flag(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out
