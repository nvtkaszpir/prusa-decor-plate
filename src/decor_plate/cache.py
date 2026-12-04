"""Render cache for ``decor-plate all --incremental``: skip jobs whose inputs have not changed.

A job's key is a SHA-256 over everything that can change its output files:

* the source of the generator's module and every ``decor_plate`` module it imports (transitively),
  plus the rendering and validation modules (``RENDER_MODULES``) and their imports. Other families
  are not included, so editing one family leaves every other family's key unchanged;
* the job's options and the output settings (resolution, inversion, which files are written);
* the versions of the numeric and imaging libraries the output depends on.

Keys are stored per output stem in ``CACHE_FILE`` inside the output directory.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

CACHE_FILE = ".decor-plate-cache.json"
"""Manifest of ``{stem: key}`` written next to the outputs."""

PACKAGE = "decor_plate"
RENDER_MODULES = ("decor_plate.render", "decor_plate.validate")
"""Modules that write the output files or decide their PASS/FAIL status, hashed into every key."""

LIBRARIES = ("numpy", "scipy", "shapely", "pillow", "contourpy")
"""Third-party libraries whose version can change the output."""

OUTPUT_SETTINGS = ("dpi", "validate_dpi", "invert", "no_validate", "no_preview", "no_svg", "preview_width")
"""``argparse`` attributes of ``all`` that change which files are written or their content."""


def _module_file(name: str) -> Path | None:
    module = sys.modules.get(name)
    if module is None:
        __import__(name)
        module = sys.modules[name]
    path = getattr(module, "__file__", None)
    return Path(path) if path else None


def _imports(name: str, path: Path) -> set[str]:
    """``decor_plate`` modules imported by the module ``name`` (absolute and relative imports)."""
    found: set[str] = set()
    package = name.rpartition(".")[0] if path.name != "__init__.py" else name
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.split(".")[0] == PACKAGE)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(parts + ([base] if base else []))
            if base.split(".")[0] != PACKAGE:
                continue
            found.add(base)
            # ``from decor_plate import geometry`` imports a submodule, not a name.
            found.update(f"{base}.{a.name}" for a in node.names if _is_module(f"{base}.{a.name}"))
    return found


def _is_module(name: str) -> bool:
    try:
        return _module_file(name) is not None
    except ImportError:
        return False


@cache
def closure(name: str) -> tuple[Path, ...]:
    """Source files of ``name`` and every ``decor_plate`` module it imports, transitively, sorted."""
    seen: dict[str, Path] = {}
    todo = [name]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        path = _module_file(current)
        if path is None:
            continue
        seen[current] = path
        todo.extend(_imports(current, path) - seen.keys())
    return tuple(sorted(set(seen.values())))


@cache
def _sources_digest(module: str) -> str:
    files = sorted(set(closure(module)) | {p for m in RENDER_MODULES for p in closure(m)})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for library in LIBRARIES:
        try:
            digest.update(f"{library}={metadata.version(library)}".encode())
        except metadata.PackageNotFoundError:
            digest.update(f"{library}=missing".encode())
    return digest.hexdigest()


def job_key(module: str, options: dict[str, Any], settings: dict[str, Any]) -> str:
    """Cache key of one job: generator ``module`` sources, its ``options`` and the output ``settings``."""
    payload = json.dumps({"options": options, "settings": settings}, sort_keys=True, default=str)
    return hashlib.sha256((_sources_digest(module) + payload).encode()).hexdigest()


def load(out: Path) -> dict[str, str]:
    """The manifest in ``out``, or an empty one if it is missing or unreadable."""
    try:
        data = json.loads((out / CACHE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def save(out: Path, manifest: dict[str, str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(sorted(manifest.items())), indent=1) + "\n"
    (out / CACHE_FILE).write_text(text, encoding="utf-8")
