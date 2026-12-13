"""The `photo` command: photograph -> verified STL, height map, comparison picture, report."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from photo_scenes import BlurredTruth, relief_scene

from photo_to_relief import cli
from photo_to_relief.exporters.stl_reader import read_stl, weld_triangles
from photo_to_relief.mesh.validation import validate_mesh

WIDTH_MM = 120.0  # the 240 x 320 px scene becomes a 120 x 160 mm panel


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """A synthetic photograph in a folder whose name has non-ASCII characters and a space."""
    height, picture = relief_scene()
    folder = tmp_path / "Masaüstü" / "my photos"
    folder.mkdir(parents=True)
    path = folder / "foto 1.png"
    cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1].tofile(path)
    monkeypatch.setattr(cli, "ESTIMATOR_FACTORY", lambda key, device: BlurredTruth(height))
    return path


def run(capsys, *args: str) -> tuple[int, str, str]:
    code = cli.main(["photo", *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_photo_writes_verified_stl_and_pictures(scene, tmp_path, capsys):
    out = tmp_path / "result"
    code, stdout, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(out), "--quiet")
    assert code == cli.EXIT_OK, err
    for name in ("relief.stl", "heightmap_16bit.png", "comparison.png", "report.txt"):
        assert (out / name).is_file(), name
    mesh = weld_triangles(read_stl(out / "relief.stl").triangles)
    assert validate_mesh(mesh).is_valid
    size = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
    assert size[0] == pytest.approx(WIDTH_MM, abs=0.01)
    assert size[1] == pytest.approx(160.0, abs=0.01)
    assert size[2] == pytest.approx(36.0, abs=0.01)
    assert "reaches the whole surface" in (out / "report.txt").read_text(encoding="utf-8")
    assert "relief.stl" in stdout


def test_preview_writes_no_stl(scene, tmp_path, capsys):
    out = tmp_path / "preview"
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(out), "--preview", "--quiet")
    assert code == cli.EXIT_OK, err
    assert (out / "comparison.png").is_file() and (out / "heightmap_16bit.png").is_file()
    assert not (out / "relief.stl").exists()


def test_default_output_folder_is_next_to_the_photo(scene, capsys):
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--preview", "--quiet")
    assert code == cli.EXIT_OK, err
    assert (scene.parent / "foto 1_relief" / "comparison.png").is_file()


def test_output_folder_is_created(scene, tmp_path, capsys):
    out = tmp_path / "a" / "b" / "c"
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(out), "--preview", "--quiet")
    assert code == cli.EXIT_OK, err
    assert out.is_dir()


@pytest.mark.parametrize("corners", ["0,0;10,0", "0,0;a,0;10,10;0,10", "0,0;900,0;900,319;0,319",
                                     "0,0;0,300;230,300;230,0"])
def test_bad_corners_exit_1(scene, tmp_path, capsys, corners):
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(tmp_path / "x"),
                       "--corners", corners, "--quiet")
    assert code == cli.EXIT_INPUT
    assert "ERROR:" in err and "Traceback" not in err


def test_corners_and_ellipse_together_exit_1(scene, tmp_path, capsys):
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(tmp_path / "x"),
                       "--corners", "0,0;240,0;240,320;0,320", "--ellipse", "120,160,100,140", "--quiet")
    assert code == cli.EXIT_INPUT and "ERROR:" in err


def test_round_panel_from_an_ellipse(scene, tmp_path, capsys):
    out = tmp_path / "round"
    code, _, err = run(capsys, str(scene), "--width", "100", "--height", "100", "--shape", "round",
                       "--ellipse", "120,160,110,110", "--out", str(out), "--quiet")
    assert code == cli.EXIT_OK, err
    assert validate_mesh(weld_triangles(read_stl(out / "relief.stl").triangles)).is_valid


def test_missing_model_names_the_download_command(scene, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "ESTIMATOR_FACTORY", cli.load_installed_estimator)
    monkeypatch.setenv("PHOTO_TO_RELIEF_MODELS", str(tmp_path / "no_models_here"))
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(tmp_path / "x"), "--quiet")
    assert code == cli.EXIT_INPUT
    assert "photo-to-relief models --download" in err
    assert not (tmp_path / "no_models_here").exists(), "nothing may be downloaded unasked"


def test_too_many_samples_exit_1(scene, tmp_path, capsys):
    code, _, err = run(capsys, str(scene), "--width", "20000", "--pitch", "0.1", "--out", str(tmp_path / "x"),
                       "--quiet")
    assert code == cli.EXIT_INPUT
    assert "million samples" in err


def test_shading_method_needs_no_model(scene, tmp_path, capsys, monkeypatch):
    def no_model(key, device):
        raise AssertionError("the depth model must not be loaded for --method shading")

    monkeypatch.setattr(cli, "ESTIMATOR_FACTORY", no_model)
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--method", "shading",
                       "--out", str(tmp_path / "s"), "--preview", "--quiet")
    assert code == cli.EXIT_OK, err


def test_settings_reach_the_relief(scene, tmp_path, capsys):
    out = tmp_path / "deep"
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--depth", "12", "--tool", "3",
                       "--out", str(out), "--quiet")
    assert code == cli.EXIT_OK, err
    mesh = weld_triangles(read_stl(out / "relief.stl").triangles)
    top, bottom = float(mesh.vertices[:, 2].max()), float(mesh.vertices[:, 2].min())
    deepest_cut = top - float(np.min(mesh.vertices[mesh.vertices[:, 2] > bottom + 1.0, 2]))
    assert deepest_cut == pytest.approx(12.0, abs=0.2)
    assert "tool 3 mm" in (out / "report.txt").read_text(encoding="utf-8")


def test_mask_fills_an_object_in_front_of_the_panel(tmp_path, capsys, monkeypatch):
    height, picture = relief_scene()
    picture[20:90, 150:220] = (40, 40, 40)  # a dark object in front of the panel
    path = tmp_path / "occluded.png"
    cv2.imencode(".png", cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))[1].tofile(path)
    monkeypatch.setattr(cli, "ESTIMATOR_FACTORY", lambda key, device: BlurredTruth(height))

    def darkest_in_box(*extra: str) -> int:
        """Darkest value where the object was, in the photograph half of comparison.png."""
        out = tmp_path / ("masked" if extra else "plain")
        code, _, err = run(capsys, str(path), "--width", str(WIDTH_MM), "--out", str(out), "--preview", "--quiet",
                           *extra)
        assert code == cli.EXIT_OK, err
        comparison = cv2.imdecode(np.fromfile(out / "comparison.png", np.uint8), cv2.IMREAD_GRAYSCALE)
        scale = comparison.shape[0] / 320
        return int(comparison[int(28 * scale):int(82 * scale), int(158 * scale):int(212 * scale)].min())

    assert darkest_in_box() < 60
    assert darkest_in_box("--mask", "145,15;225,15;225,95;145,95") > 100, "the object must be filled away"


def test_bad_mask_exit_1(scene, tmp_path, capsys):
    code, _, err = run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(tmp_path / "m"),
                       "--mask", "10,10;20,20", "--quiet")
    assert code == cli.EXIT_INPUT and "--mask" in err


def test_missing_photo_exit_1(tmp_path, capsys):
    code, _, err = run(capsys, str(tmp_path / "nothing.jpg"), "--width", "100", "--quiet")
    assert code == cli.EXIT_INPUT and "not found" in err


def test_report_lists_the_command_settings(scene, tmp_path, capsys):
    out = tmp_path / "r"
    run(capsys, str(scene), "--width", str(WIDTH_MM), "--out", str(out), "--preview", "--quiet")
    report = (out / "report.txt").read_text(encoding="utf-8")
    assert "photo-to-relief" in report and Path(scene).name in report
