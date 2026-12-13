"""Command-line interface. All lengths are millimetres.

    photo-to-relief photo PICTURE --width 600            photograph -> STL + height map + pictures
    photo-to-relief build HEIGHTMAP --width 300 --out relief.stl
    photo-to-relief models [--download]
    photo-to-relief inspect relief.stl
    photo-to-relief demo --out out

Exit codes: 0 success, 1 invalid input or parameters, 2 mesh invalid or export
verification failed, 3 material limits violated (only with ``--strict``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from photo_to_relief import __version__
from photo_to_relief.ai.depth_estimation import DepthEstimator, load_estimator
from photo_to_relief.ai.model_manager import download_model, is_installed, model_directory
from photo_to_relief.ai.model_registry import DEFAULT_DEPTH_MODEL, REGISTRY, get_model
from photo_to_relief.cnc.material_profiles import MDF_36, MaterialProfile, ToolType
from photo_to_relief.core.configuration.parameters import (
    BorderLevel,
    GeometryMode,
    HeightAdjustments,
    MeshQuality,
    ReliefParameters,
)
from photo_to_relief.core.errors import ParameterError, PhotoToReliefError
from photo_to_relief.core.progress import TaskContext
from photo_to_relief.exporters.stl_reader import read_stl, weld_triangles
from photo_to_relief.exporters.verification import VerificationLevel
from photo_to_relief.heightmap.loader import load_height_map, save_height_map
from photo_to_relief.mesh.validation import validate_mesh
from photo_to_relief.photo.parameters import PanelShape, PhotoRegion, PhotoReliefParameters, ShapeSource
from photo_to_relief.photo.pipeline import photo_relief
from photo_to_relief.photo.rectify import load_colour
from photo_to_relief.pipeline.relief_pipeline import export_stl, generate_relief
from photo_to_relief.regions import (
    parse_corners,
    parse_ellipse,
    parse_light,
    parse_polygon,
    region_aspect,
    whole_picture,
)

EXIT_OK, EXIT_INPUT, EXIT_INVALID, EXIT_LIMITS = 0, 1, 2, 3
TOOL_TYPES = {"ball": ToolType.BALL_NOSE, "flat": ToolType.FLAT_END}


def load_installed_estimator(model_key: str, device: str | None) -> DepthEstimator:
    """Load an installed depth model; never downloads."""
    return load_estimator(get_model(model_key), device)


#: How the `photo` command gets its depth model. Tests replace it with a stand-in.
ESTIMATOR_FACTORY: Callable[[str, str | None], DepthEstimator] = load_installed_estimator


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-to-relief",
        description="Turn a photograph of a relief into a clean, watertight STL for 3-axis CNC. "
                    "All lengths are millimetres.",
    )
    parser.add_argument("--version", action="version", version=f"photo-to-relief {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    photo = commands.add_parser(
        "photo", help="photograph of a relief -> verified STL, 16-bit height map, comparison picture",
        description="Photograph of a relief -> verified STL, 16-bit height map, comparison picture and report.")
    photo.add_argument("input", type=Path, help="photograph (JPG, PNG, ...)")
    photo.add_argument("--width", type=float, required=True, help="finished panel width in mm")
    photo.add_argument("--height", type=float, default=None,
                       help="finished panel height in mm (default: the proportions of the marked area)")
    photo.add_argument("--out", type=Path, default=None,
                       help="output folder (default: <picture name>_relief next to the picture)")
    where = photo.add_argument_group("where the panel is in the picture (pixels; default: the whole picture)")
    where.add_argument("--corners", default=None,
                       help="'x,y;x,y;x,y;x,y': top left, top right, bottom right, bottom left; perspective is removed")
    where.add_argument("--ellipse", default=None, help="'cx,cy,rx,ry': centre and radii of a round panel")
    where.add_argument("--inset", type=float, default=0.0,
                       help="stay this fraction of the panel size inside the marked area (0-0.2), to drop a frame")
    where.add_argument("--mask", action="append", default=[],
                       help="'x,y;x,y;x,y;...': outline of something in front of the panel or of background "
                            "showing through; filled from its surroundings. Repeat for several areas")
    shape = photo.add_argument_group("panel and machining")
    shape.add_argument("--shape", choices=[s.value for s in PanelShape], default="rectangle")
    shape.add_argument("--depth", type=float, default=20.0, help="deepest cut below the stock face in mm")
    shape.add_argument("--thickness", type=float, default=36.0, help="stock (block) thickness in mm")
    shape.add_argument("--tool", type=float, default=6.0, help="finishing tool diameter in mm")
    shape.add_argument("--tool-type", choices=sorted(TOOL_TYPES), default="ball")
    shape.add_argument("--pitch", type=float, default=None,
                       help="height sample spacing in mm (default: tool diameter / 8, at most 1 mm)")
    look = photo.add_argument_group("how the surface is read from the picture")
    look.add_argument("--method", choices=[s.value for s in ShapeSource], default="depth",
                      help="depth: AI depth model for the overall shape + shading for detail (default); "
                           "shading: light and shade only, for flat wave or line panels")
    look.add_argument("--light", default=None,
                      help="--method shading: direction towards the light 'x,y' (x right, y down; default 0,-1 = above)")
    look.add_argument("--detail", type=float, default=1.0, help="how much fine detail from the shading is added (0 = none)")
    look.add_argument("--local-contrast", type=float, default=1.0,
                      help="0-1: how strongly every part of the panel gets its share of the depth")
    look.add_argument("--ground-order", type=int, default=4,
                      help="1-6: shape of the background removed from the depth estimate (1 = tilt only)")
    look.add_argument("--clean", type=float, default=1.0, help="surface cleaning: 0 off, 1 normal, 2 strong")
    look.add_argument("--gamma", type=float, default=1.0, help="below 1 lifts the low areas, above 1 flattens them")
    look.add_argument("--smooth", type=float, default=None, help="extra smoothing in mm (default: tool radius / 4)")
    look.add_argument("--edge-land", type=float, default=5.0, help="flat band along the outline in mm")
    look.add_argument("--edge-blend", type=float, default=35.0, help="width over which the relief eases to the edge, mm")
    model = photo.add_argument_group("depth model")
    model.add_argument("--model", default=DEFAULT_DEPTH_MODEL, help="depth model key (see: photo-to-relief models)")
    model.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    model.add_argument("--download-model", action="store_true",
                       help="download the depth model first if it is missing (one time, about 100 MB)")
    run = photo.add_argument_group("output")
    run.add_argument("--preview", action="store_true", help="height map and pictures only, no STL")
    run.add_argument("--strict", action="store_true", help="exit with code 3 when material limits are violated")
    run.add_argument("--quiet", action="store_true", help="no progress lines")

    build = commands.add_parser("build", help="height map -> validated solid -> verified STL")
    build.add_argument("input", type=Path, help="height map (16-bit PNG/TIFF, float TIFF, NPY, ...)")
    build.add_argument("--out", type=Path, required=True, help="STL file to write")
    build.add_argument("--width", type=float, required=True, help="overall model width in mm")
    build.add_argument("--height", type=float, default=None,
                       help="overall model height in mm (default: keep the image aspect ratio)")
    build.add_argument("--mode", choices=[m.value for m in GeometryMode], default="solid")
    build.add_argument("--relief-height", type=float, default=10.0, help="positive/solid: relief span in mm")
    build.add_argument("--base", type=float, default=5.0, help="positive: base thickness in mm")
    build.add_argument("--background-elevation", type=float, default=0.0)
    build.add_argument("--total-thickness", type=float, default=36.0, help="solid/negative: block thickness in mm")
    build.add_argument("--max-cut-depth", type=float, default=10.0, help="negative: deepest cut in mm")
    build.add_argument("--background-depth", type=float, default=0.0)
    build.add_argument("--border", type=float, default=0.0, help="border width in mm")
    build.add_argument("--border-level", choices=[b.value for b in BorderLevel], default="top")
    build.add_argument("--border-z", type=float, default=None)
    build.add_argument("--quality", choices=[q.value for q in MeshQuality], default="source")
    build.add_argument("--pitch", type=float, default=None, help="target vertex spacing in mm")
    build.add_argument("--smooth", type=float, default=0.0, help="Gaussian smoothing sigma in mm")
    build.add_argument("--invert", action="store_true", help="invert the height map")
    build.add_argument("--gamma", type=float, default=1.0)
    build.add_argument("--stock", type=float, default=MDF_36.stock_thickness_mm, help="stock thickness in mm")
    build.add_argument("--max-depth", type=float, default=MDF_36.max_machining_depth_mm)
    build.add_argument("--min-remaining", type=float, default=MDF_36.min_remaining_thickness_mm)
    build.add_argument("--safe-margin", type=float, default=MDF_36.safe_margin_mm)
    build.add_argument("--tool-diameter", type=float, default=MDF_36.tool_diameter_mm)
    build.add_argument("--ascii", action="store_true", help="write ASCII STL instead of binary")
    build.add_argument("--verify", choices=[v.value for v in VerificationLevel], default="full")
    build.add_argument("--report", type=Path, default=None, help="write the full report as JSON")
    build.add_argument("--strict", action="store_true", help="fail when material limits are violated")
    build.add_argument("--quiet", action="store_true")

    models = commands.add_parser("models", help="list the depth models and their licences")
    models.add_argument("--download", action="store_true", help="download the default depth model (one time, ~100 MB)")

    inspect = commands.add_parser("inspect", help="read an STL, weld it and validate the mesh")
    inspect.add_argument("input", type=Path)

    demo = commands.add_parser("demo", help="end-to-end check on a synthetic height map (no AI, no download)")
    demo.add_argument("--out", type=Path, default=Path("out"))
    demo.add_argument("--size", type=int, default=1024, help="height map size in pixels")
    return parser


def _progress(quiet: bool) -> TaskContext:
    if quiet:
        return TaskContext()
    last = {"message": ""}

    def callback(fraction: float, message: str) -> None:
        if message and message != last["message"]:
            last["message"] = message
            print(f"[{fraction * 100:5.1f} %] {message}", file=sys.stderr)

    return TaskContext(callback)


def _save_picture(path: Path, picture: np.ndarray) -> None:
    cv2.imencode(".png", picture)[1].tofile(path)


def _photo_region(args: argparse.Namespace, rows: int, cols: int) -> PhotoRegion:
    if args.corners is not None and args.ellipse is not None:
        raise ParameterError("Give either --corners or --ellipse, not both.")
    masks = tuple(parse_polygon(text) for text in args.mask)
    if args.ellipse is not None:
        return PhotoRegion(ellipse=parse_ellipse(args.ellipse), inset=args.inset, masks=masks)
    corners = parse_corners(args.corners) if args.corners is not None else whole_picture(rows, cols)
    return PhotoRegion(corners=corners, inset=args.inset, masks=masks)


def _photo(args: argparse.Namespace) -> int:
    ctx = _progress(args.quiet)
    rgb, sha256 = load_colour(args.input)
    rows, cols = rgb.shape[:2]
    region = _photo_region(args, rows, cols)
    region.validate(rgb.shape)
    height_mm = args.height if args.height is not None else args.width / region_aspect(region)
    params = PhotoReliefParameters(
        width_mm=args.width, height_mm=height_mm, shape=PanelShape(args.shape), relief_depth_mm=args.depth,
        tool_diameter_mm=args.tool, tool_type=TOOL_TYPES[args.tool_type], output_pitch_mm=args.pitch,
        shape_source=ShapeSource(args.method), ground_order=args.ground_order, local_contrast=args.local_contrast,
        clean_strength=args.clean, detail_strength=args.detail, gamma=args.gamma, smoothing_mm=args.smooth,
        edge_land_mm=args.edge_land, edge_blend_mm=args.edge_blend,
        **({"light": parse_light(args.light)} if args.light is not None else {}),
    )
    params.validate()
    if not (args.thickness > args.depth > 0.0):
        raise ParameterError(f"--thickness ({args.thickness:g} mm) must be larger than --depth ({args.depth:g} mm).")

    estimator = None
    if params.shape_source is ShapeSource.DEPTH:
        spec = get_model(args.model)
        if args.download_model and not is_installed(spec):
            print(f"Downloading {spec.name} (weights licence {spec.weights_license}) ...", file=sys.stderr)
            download_model(spec)
        estimator = ESTIMATOR_FACTORY(args.model, args.device)

    result = photo_relief(rgb, region, params, estimator, description=args.input.name, sha256=sha256,
                          ctx=ctx.subrange(0.0, 0.4 if not args.preview else 1.0))
    out = args.out if args.out is not None else args.input.parent / f"{args.input.stem}_relief"
    out.mkdir(parents=True, exist_ok=True)
    _save_picture(out / "comparison.png", result.diagnostics["comparison"])
    save_height_map(out / "heightmap_16bit.png", result.heightfield.data, bit_depth=16)
    report = [
        f"photo-to-relief {__version__}",
        f"picture: {args.input.name} ({cols} x {rows} px, SHA-256 {sha256})",
        "",
        *result.summary_lines(),
        "",
        f"heightmap_16bit.png: 16-bit; white = stock face, black = {result.relief_height_mm:.2f} mm below it",
        "comparison.png: the photograph next to the generated surface",
    ]
    code = EXIT_OK
    if not args.preview:
        material = MaterialProfile(
            stock_thickness_mm=args.thickness, tool_diameter_mm=args.tool, tool_type=TOOL_TYPES[args.tool_type],
            max_machining_depth_mm=min(MDF_36.max_machining_depth_mm, args.thickness))
        solid = ReliefParameters(
            width_mm=params.width_mm, height_mm=params.height_mm, mode=GeometryMode.SOLID,
            relief_height_mm=result.relief_height_mm, total_thickness_mm=args.thickness)
        relief = generate_relief(result.heightfield, solid, material, ctx=ctx.subrange(0.4, 0.7))
        report += ["", relief.inspection.to_text()]
        if not relief.inspection.export_allowed:
            report += ["", "NOT EXPORTED: the mesh failed validation."]
            code = EXIT_INVALID
        else:
            export = export_stl(relief, out / "relief.stl", level=VerificationLevel.FULL, ctx=ctx.subrange(0.7, 1.0))
            report += ["", *export.summary_lines()]
            if not export.verified:
                code = EXIT_INVALID
            elif args.strict and not relief.inspection.cnc.material_limits_ok:
                code = EXIT_LIMITS
    (out / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(result.summary_lines()))
    print()
    written = ["comparison.png", "heightmap_16bit.png", "report.txt"]
    if (out / "relief.stl").is_file() and not args.preview:
        written.insert(0, "relief.stl")
    print(f"Written to {out}: {', '.join(written)}")
    if code == EXIT_INVALID:
        print("NOT EXPORTED or NOT VERIFIED: see report.txt.")
    elif code == EXIT_LIMITS:
        print("Material limits violated: see report.txt.")
    return code


def _build(args: argparse.Namespace) -> int:
    params = ReliefParameters(
        width_mm=args.width,
        height_mm=args.height,
        mode=GeometryMode(args.mode),
        relief_height_mm=args.relief_height,
        base_thickness_mm=args.base,
        background_elevation_mm=args.background_elevation,
        total_thickness_mm=args.total_thickness,
        max_cut_depth_mm=args.max_cut_depth,
        background_depth_mm=args.background_depth,
        border_width_mm=args.border,
        border_level=BorderLevel(args.border_level),
        border_custom_z_mm=args.border_z,
        mesh_quality=MeshQuality(args.quality),
        target_pitch_mm=args.pitch,
        smoothing_sigma_mm=args.smooth,
        adjustments=HeightAdjustments(invert=args.invert, gamma=args.gamma),
    )
    material = MaterialProfile(
        stock_thickness_mm=args.stock,
        max_machining_depth_mm=args.max_depth,
        min_remaining_thickness_mm=args.min_remaining,
        safe_margin_mm=args.safe_margin,
        tool_diameter_mm=args.tool_diameter,
    )
    ctx = _progress(args.quiet)
    heightfield = load_height_map(args.input)
    result = generate_relief(heightfield, params, material, ctx=ctx.subrange(0.0, 0.6))
    print(result.inspection.to_text())
    print()

    payload = {"inspection": result.inspection.to_dict(), "export": None}
    code = EXIT_OK
    if not result.inspection.export_allowed:
        print("NOT EXPORTED: the mesh failed validation.")
        code = EXIT_INVALID
    else:
        export = export_stl(
            result, args.out, ascii_format=args.ascii,
            level=VerificationLevel(args.verify), ctx=ctx.subrange(0.6, 1.0),
        )
        print("\n".join(export.summary_lines()))
        payload["export"] = export.to_dict()
        if not export.verified:
            code = EXIT_INVALID
    if code == EXIT_OK and args.strict and not result.inspection.cnc.material_limits_ok:
        code = EXIT_LIMITS
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.report}")
    return code


def _models(args: argparse.Namespace) -> int:
    if args.download:
        spec = get_model(DEFAULT_DEPTH_MODEL)
        print(f"{spec.name}: files in {download_model(spec)}")
        return EXIT_OK
    for spec in REGISTRY.values():
        usable = "usable" if spec.commercial_use else "NOT usable (non-commercial weights)"
        installed = "installed" if is_installed(spec) else "not installed"
        print(f"{spec.key}: {spec.name}, {spec.parameters_millions:g} M parameters; code {spec.code_license}, "
              f"weights {spec.weights_license}; {usable}; {installed}")
        print(f"    licence read from {spec.license_source} on {spec.verified_on}; folder {model_directory(spec)}")
    return EXIT_OK


def _inspect(args: argparse.Namespace) -> int:
    data = read_stl(args.input)
    mesh = weld_triangles(data.triangles)
    report = validate_mesh(mesh)
    print(f"{args.input} ({data.file_format} STL, {data.file_bytes:,} bytes, header: {data.header!r})")
    print("Unit: STL stores none; photo-to-relief files are millimetres.")
    print("\n".join(report.summary_lines()))
    return EXIT_OK if report.is_valid else EXIT_INVALID


def synthetic_height_map(size: int) -> np.ndarray:
    """Deterministic test relief: a dome, concentric ripples and a diagonal ramp, in 0..1."""
    axis = np.linspace(-1.0, 1.0, size)
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    dome = np.sqrt(np.clip(1.0 - (radius / 0.85) ** 2, 0.0, 1.0))
    ripples = 0.08 * np.cos(radius * 40.0) * (radius < 0.85)
    ramp = 0.15 * (x + y + 2.0) / 4.0
    field = 0.7 * dome + ripples + ramp
    field -= field.min()
    return field / field.max()


def _demo(args: argparse.Namespace) -> int:
    if args.size < 2:
        raise PhotoToReliefError("--size must be at least 2.")
    out = args.out
    source = save_height_map(out / "demo_heightmap_16bit.png", synthetic_height_map(args.size), bit_depth=16)
    print(f"Synthetic 16-bit height map written to {source}\n")
    namespace = _parser().parse_args([
        "build", str(source), "--out", str(out / "demo_relief.stl"),
        "--width", "300", "--mode", "solid", "--relief-height", "12", "--total-thickness", "36",
        "--report", str(out / "demo_report.json"),
    ])
    return _build(namespace)


COMMANDS = {"photo": _photo, "build": _build, "models": _models, "inspect": _inspect, "demo": _demo}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except PhotoToReliefError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_INPUT


if __name__ == "__main__":
    sys.exit(main())
