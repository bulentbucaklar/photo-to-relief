"""Architecture rules, enforced by reading the source.

* AI inference is separate from geometry creation: the geometry, mesh, CNC and
  exporter packages may not import an AI framework, nor the ``ai`` package.
* Lower layers never import higher ones.
* Importing the package does not load an AI framework (the CLI and the geometry work without one).
* No module leaves a critical function as a placeholder.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import photo_to_relief

ROOT = Path(photo_to_relief.__file__).parent
AI_LIBRARIES = {"torch", "torchvision", "transformers", "onnxruntime", "tensorflow", "timm"}
GUI_LIBRARIES = {"PySide6", "PyQt5", "PyQt6", "shiboken6", "moderngl", "OpenGL", "tkinter"}
ENGINE_PACKAGES = {"core", "heightmap", "geometry", "mesh", "cnc", "exporters", "pipeline", "imaging"}

#: Package -> packages it is allowed to import from (besides itself).
LAYERS = {
    "core": set(),
    "heightmap": {"core"},
    "geometry": {"core", "heightmap"},
    "mesh": {"core", "geometry"},
    "cnc": {"core"},
    "exporters": {"core", "geometry", "mesh"},
    "pipeline": {"core", "heightmap", "geometry", "mesh", "cnc", "exporters"},
    "imaging": {"core", "heightmap"},
    "ai": {"core"},
    "photo": {"core", "heightmap", "cnc", "imaging", "ai"},
}


def sources() -> list[tuple[str, Path, ast.Module]]:
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        package = relative.parts[0] if len(relative.parts) > 1 else ""
        found.append((package, path, ast.parse(path.read_text(encoding="utf-8"))))
    return found


def imported_modules(tree: ast.Module, *, top_level_only: bool = False) -> set[str]:
    names: set[str] = set()
    nodes = tree.body if top_level_only else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_no_gui_library_is_used():
    offenders = [
        str(path.relative_to(ROOT))
        for _, path, tree in sources()
        if any(name.split(".")[0] in GUI_LIBRARIES for name in imported_modules(tree))
    ]
    assert offenders == [], f"modules import a GUI library: {offenders}"


def test_geometry_path_is_free_of_ai():
    offenders = []
    for package, path, tree in sources():
        if package not in ENGINE_PACKAGES:
            continue
        for name in imported_modules(tree):
            if name.split(".")[0] in AI_LIBRARIES or name.startswith("photo_to_relief.ai"):
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert offenders == [], offenders


def test_ai_frameworks_are_imported_lazily():
    """torch and transformers are optional: no module may import them at module level."""
    offenders = [
        f"{path.relative_to(ROOT)} imports {name}"
        for _, path, tree in sources()
        for name in imported_modules(tree, top_level_only=True)
        if name.split(".")[0] in AI_LIBRARIES
    ]
    assert offenders == [], offenders


def test_importing_the_package_and_cli_loads_no_ai_framework():
    code = ("import sys, photo_to_relief, photo_to_relief.cli; "
            "print(','.join(sorted(m for m in ('torch', 'transformers') if m in sys.modules)))")
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == ""


def test_layers_only_depend_downward():
    offenders = []
    for package, path, tree in sources():
        if package not in LAYERS:
            continue
        allowed = LAYERS[package] | {package}
        for name in imported_modules(tree):
            parts = name.split(".")
            if parts[0] == "photo_to_relief" and len(parts) > 1 and parts[1] not in allowed:
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert offenders == [], offenders


def test_only_the_open_modules_are_present():
    packages = {path.name for path in ROOT.iterdir() if path.is_dir() and not path.name.startswith("__")}
    assert packages == set(LAYERS), f"unexpected packages: {sorted(packages ^ set(LAYERS))}"
    photo = {path.stem for path in (ROOT / "photo").glob("*.py")}
    assert photo == {"__init__", "parameters", "pipeline", "rectify", "shading", "finishing"}


def test_no_placeholder_implementations():
    """No function body that is only ``pass``, ``...`` or ``raise NotImplementedError``."""
    offenders = []
    for _, path, tree in sources():
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                                 and isinstance(n.value.value, str))]
            if not body:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name} (docstring only)")
                continue
            only = body[0] if len(body) == 1 else None
            if isinstance(only, ast.Pass) or (
                isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis
            ) or (
                isinstance(only, ast.Raise) and "NotImplementedError" in ast.dump(only)
            ):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.name}")
    assert offenders == [], offenders


def test_no_todo_markers_in_engine_code():
    offenders = [
        f"{path.relative_to(ROOT)}:{number}"
        for package, path, _ in sources() if package in ENGINE_PACKAGES
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(marker in line for marker in ("TODO", "FIXME", "XXX"))
    ]
    assert offenders == [], offenders
