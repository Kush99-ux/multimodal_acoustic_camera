"""
pytest collection guard (C-07).

pytest may only collect the isolated test modules listed in
``test/__init__.py::SAFE_TEST_MODULES``. Everything else -- manual hardware
scripts in ``test/``, the root-level hardware scripts, ``scratch/``,
``benchmark/``, ``reference_original/`` (including its virtual environment)
and every other directory -- is ignored *before* it is imported, so pytest
discovery can never open a camera, start PortAudio or import
``config/local_settings.py``.

The allow-list is read with ``ast`` from ``test/__init__.py``; this file
imports no project code.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_TEST_DIR = _ROOT / "test"


def _read_safe_modules() -> frozenset:
    tree = ast.parse((_TEST_DIR / "__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SAFE_TEST_MODULES"
            for target in node.targets
        ):
            return frozenset(ast.literal_eval(node.value))
    raise RuntimeError("test/__init__.py must define SAFE_TEST_MODULES")


SAFE_TEST_MODULES = _read_safe_modules()
_ALLOWED_TEST_FILES = {f"{name}.py" for name in SAFE_TEST_MODULES} | {"__init__.py"}


def is_collection_allowed(path: Path) -> bool:
    """Return True only for the test/ directory and allow-listed files in it."""
    path = Path(path).resolve()
    if path == _ROOT:
        return True
    try:
        relative = path.relative_to(_ROOT)
    except ValueError:
        return False  # outside the repository
    if path.is_dir():
        return relative.parts == ("test",)
    if relative.parts[:-1] == () and path.name == "conftest.py":
        return True
    return relative.parts[:-1] == ("test",) and path.name in _ALLOWED_TEST_FILES


def pytest_ignore_collect(collection_path, config):
    return None if is_collection_allowed(collection_path) else True
