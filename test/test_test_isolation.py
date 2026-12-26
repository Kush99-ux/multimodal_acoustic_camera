"""C-07: automated discovery can only reach isolated tests.

Static (AST) checks plus direct calls to the collection guard; no test
module other than this one is imported.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

_ROOT = Path(__file__).resolve().parents[1]
_TEST_DIR = _ROOT / "test"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_conftest = _load("_phase3_conftest", _ROOT / "conftest.py")
_package = _load("_phase3_test_package", _TEST_DIR / "__init__.py")
SAFE = set(_package.SAFE_TEST_MODULES)

# Top-level statements allowed in a manual script: nothing that runs.
_INERT = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_inert(node: ast.stmt) -> bool:
    if isinstance(node, _INERT):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return True  # docstring
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        # Constant definitions (literals, names, containers) are inert; any
        # call except the pure builtin ord() could run code at import time.
        value = node.value
        if value is None:
            return True
        for child in ast.walk(value):
            if isinstance(child, ast.Call):
                if not (isinstance(child.func, ast.Name) and child.func.id == "ord"):
                    return False
            if isinstance(child, (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)):
                return False
        return True
    if isinstance(node, ast.If):
        test = node.test
        return (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
        )
    return False


def _script_files():
    for path in sorted(_TEST_DIR.glob("test_*.py")):
        if path.stem not in SAFE:
            yield path
    for path in sorted(_ROOT.glob("test_*.py")):
        yield path


class DiscoveryIsolationTests(unittest.TestCase):
    def test_every_allow_listed_module_exists(self):
        for name in SAFE:
            with self.subTest(module=name):
                self.assertTrue((_TEST_DIR / f"{name}.py").is_file())

    def test_conftest_reads_the_same_allow_list(self):
        self.assertEqual(set(_conftest.SAFE_TEST_MODULES), SAFE)

    def test_manual_scripts_have_no_import_time_side_effects(self):
        scripts = list(_script_files())
        self.assertGreaterEqual(len(scripts), 20)
        for path in scripts:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            offenders = [
                f"line {node.lineno}: {type(node).__name__}"
                for node in tree.body if not _is_inert(node)
            ]
            with self.subTest(script=str(path.relative_to(_ROOT))):
                self.assertEqual(offenders, [])
                self.assertTrue(
                    any(isinstance(node, ast.If) for node in tree.body),
                    "manual script must keep a __main__ entry point",
                )

    def test_previously_unguarded_scripts_import_nothing_at_module_level(self):
        for name in ("test_acquisition", "test_heatmap", "test_music", "test_pipeline",
                     "test_precompute", "test_steering", "test_stream"):
            tree = ast.parse((_TEST_DIR / f"{name}.py").read_text(encoding="utf-8"))
            top_imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
            with self.subTest(script=name):
                self.assertEqual(top_imports, [])

    def test_pytest_guard_allows_only_safe_modules(self):
        allowed = _conftest.is_collection_allowed
        self.assertTrue(allowed(_TEST_DIR))
        self.assertTrue(allowed(_TEST_DIR / "__init__.py"))
        for name in SAFE:
            self.assertTrue(allowed(_TEST_DIR / f"{name}.py"), name)
        for blocked in (
            _TEST_DIR / "test_music.py",
            _TEST_DIR / "test_localization_baseline.py",
            _TEST_DIR / "test_multimodal_hardware.py",
            _ROOT / "test_audio_acquisition.py",
            _ROOT / "test_music_audioframe.py",
            _ROOT / "scratch",
            _ROOT / "scratch" / "test_mode4_trace.py",
            _ROOT / "benchmark",
            _ROOT / "reference_original",
            _ROOT / "demo",
            _ROOT / "hardware",
            _ROOT.parent,
        ):
            with self.subTest(path=str(blocked)):
                self.assertFalse(allowed(blocked))
                self.assertTrue(_conftest.pytest_ignore_collect(blocked, None))

    def test_unittest_package_loader_loads_only_safe_modules(self):
        loader = Mock()
        loader.loadTestsFromNames.return_value = "suite"
        result = _package.load_tests(loader, None, None)
        self.assertEqual(result, "suite")
        (names,), _kwargs = loader.loadTestsFromNames.call_args
        self.assertEqual({name.split(".", 1)[1] for name in names}, SAFE)

    def test_pytest_ini_points_at_the_test_directory(self):
        text = (_ROOT / "pytest.ini").read_text(encoding="utf-8")
        self.assertIn("testpaths = test", text)


if __name__ == "__main__":
    unittest.main()
