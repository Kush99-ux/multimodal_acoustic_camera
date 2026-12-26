"""Dependency-free source-contract checks; never import or launch the app."""

from __future__ import annotations

import ast
import builtins
import symtable
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "demo" / "app.py"
PIPELINE_PATH = ROOT / "demo" / "core" / "pipeline.py"
SETTINGS_PATH = ROOT / "config" / "settings.py"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _top_level_assignment(tree: ast.Module, name: str) -> ast.expr:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
    raise AssertionError(f"No top-level assignment found for {name}")


def _method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"No {class_node.name}.{name} method found")


def _called_attributes_in_block(statements: list[ast.stmt]) -> set[str]:
    """Collect calls in one branch without attributing nested branches to it."""
    names: set[str] = set()
    pending: list[ast.AST] = list(statements)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.If):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
        pending.extend(ast.iter_child_nodes(node))
    return names


def _key_chars(test: ast.expr) -> set[str]:
    """Extract characters from a structural `key in [ord(...)]` condition."""
    if not isinstance(test, ast.Compare):
        return set()
    if not isinstance(test.left, ast.Name) or test.left.id != "key":
        return set()
    chars: set[str] = set()
    for operator, comparator in zip(test.ops, test.comparators):
        if not isinstance(operator, (ast.In, ast.Eq)):
            continue
        for node in ast.walk(comparator):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "ord"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and len(node.args[0].value) == 1
            ):
                chars.add(node.args[0].value.lower())
    return chars


class TestAppStaticContracts(unittest.TestCase):
    """Checks documentation-critical source facts without executing project code."""

    def test_active_mode_labels_are_eight_modes(self) -> None:
        tree = _tree(APP_PATH)
        labels = _top_level_assignment(tree, "MODE_LABELS")
        self.assertIsInstance(labels, ast.Dict)
        mode_ids = [key.value for key in labels.keys if isinstance(key, ast.Constant)]
        self.assertEqual(mode_ids, list(range(1, 9)))

    def test_documented_cli_flags_exist(self) -> None:
        tree = _tree(APP_PATH)
        flags = {
            arg.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            for arg in node.args
            if isinstance(arg, ast.Constant)
            and isinstance(arg.value, str)
            and arg.value.startswith("--")
        }
        self.assertTrue(
            {
                "--simulate",
                "--stream-url",
                "--audio-device",
                "--probe-hardware",
                "--output-dir",
                "--headless-frames",
            }.issubset(flags)
        )

    def test_profile_camera_yolo_and_mode_keys_have_handlers(self) -> None:
        tree = _tree(APP_PATH)
        app_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ProfessorDemoApp"
        )
        key_method = _method(app_class, "_handle_key")
        handlers: dict[str, set[str]] = {}
        for node in ast.walk(key_method):
            if isinstance(node, ast.If):
                for char in _key_chars(node.test):
                    handlers.setdefault(char, set()).update(
                        _called_attributes_in_block(node.body)
                    )

        self.assertIn("toggle_profile_mode", handlers["p"])
        self.assertIn("toggle_camera_source", handlers["v"])
        self.assertIn("retry_camera_source", handlers["t"])
        self.assertIn("request_audio_recovery", handlers["a"])
        self.assertIn("toggle_yolo", handlers["y"])
        self.assertTrue(set("12345678").issubset(handlers))
        self.assertIn("_select_mode", handlers["1"])

    def test_pipeline_workers_perform_no_camera_lifecycle_calls(self) -> None:
        """C-19/C-02: only the supervisor starts, stops or switches cameras."""
        tree = _tree(PIPELINE_PATH)
        calls: dict[str, set[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name.endswith(("Worker", "Feed")):
                calls[node.name] = {
                    call.func.attr
                    for method in node.body
                    if isinstance(method, ast.FunctionDef) and node.name != "_Worker"
                    for call in ast.walk(method)
                    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                }
        forbidden = {"switch", "wait_for_first_frame", "start", "stop", "join", "shutdown"}
        for name in ("AcousticWorker", "CameraFrameFeed", "VisionWorker", "ComposerWorker"):
            with self.subTest(worker=name):
                self.assertEqual(calls[name] & forbidden, set())
        camera_calls = {"pipeline_camera", "report_failure", "read"}
        self.assertTrue(camera_calls <= calls["CameraFrameFeed"])
        for name in ("AcousticWorker", "VisionWorker", "ComposerWorker"):
            self.assertEqual(calls[name] & camera_calls, set())
        self.assertNotIn("detect", calls["AcousticWorker"] | calls["ComposerWorker"])

    def test_local_camera_settings_are_optional_with_empty_fallbacks(self) -> None:
        tree = _tree(SETTINGS_PATH)
        local_names = {
            "_LOCAL_ESP32_IP",
            "_LOCAL_STREAM_URL",
            "_LOCAL_MOBILE_CAMERA_URL",
        }
        imports = [
            alias.name
            for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names
        ]
        self.assertEqual(imports.count("config.local_settings"), 1)

        import_error_handlers = [
            handler
            for node in tree.body if isinstance(node, ast.Try)
            for handler in node.handlers
            if isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
        ]
        self.assertEqual(len(import_error_handlers), 1)
        # Each name is read separately, so one missing name cannot reset the
        # others (see test_configuration_privacy for the behaviour).
        for name in local_names:
            value = _top_level_assignment(tree, name)
            with self.subTest(name=name):
                self.assertIsInstance(value, ast.Call)
                self.assertEqual(value.func.id, "getattr")
                self.assertEqual(value.args[1].value, name[len("_LOCAL_"):])
                self.assertEqual(value.args[2].value, "")

    def test_camera_configuration_uses_environment_then_local_then_placeholder(self) -> None:
        tree = _tree(SETTINGS_PATH)
        expected = {
            "ESP32_IP": ("ESP32_IP", "_LOCAL_ESP32_IP", "<configure-esp32-host>"),
            "STREAM_URL": (
                "ESP32_STREAM_URL", "_LOCAL_STREAM_URL",
                "http://configure-esp32-camera:81/stream",
            ),
            "MOBILE_CAMERA_URL": (
                "MOBILE_CAMERA_URL", "_LOCAL_MOBILE_CAMERA_URL",
                "http://configure-mobile-camera:8080/video",
            ),
        }
        for setting, (environment_key, local_name, fallback) in expected.items():
            with self.subTest(setting=setting):
                expression = _top_level_assignment(tree, setting)
                self.assertIsInstance(expression, ast.BoolOp)
                self.assertIsInstance(expression.op, ast.Or)
                self.assertEqual(len(expression.values), 3)

                environment = expression.values[0]
                self.assertIsInstance(environment, ast.Call)
                self.assertIsInstance(environment.func, ast.Attribute)
                self.assertEqual(environment.func.attr, "get")
                self.assertEqual(environment.args[0].value, environment_key)
                self.assertIsInstance(expression.values[1], ast.Name)
                self.assertEqual(expression.values[1].id, local_name)
                self.assertIsInstance(expression.values[2], ast.Constant)
                self.assertEqual(expression.values[2].value, fallback)

    def test_active_code_uses_no_undefined_global_name(self) -> None:
        """A missing import in a hardware-only branch must not reach the user."""
        root = SETTINGS_PATH.parents[1]

        def tables(table):
            yield table
            for child in table.get_children():
                yield from tables(child)

        for folder in ("acoustic", "config", "demo", "fusion", "hardware", "pipeline", "vision"):
            for path in sorted((root / folder).rglob("*.py")):
                if path.name == "local_settings.py":
                    continue  # private: never opened
                source = path.read_text(encoding="utf-8")
                if "import *" in source:
                    continue
                module = symtable.symtable(source, str(path), "exec")
                every = list(tables(module))
                known = set(dir(builtins)) | {"__file__", "__path__"}
                known |= {s.get_name() for s in module.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
                known |= {s.get_name() for t in every for s in t.get_symbols() if s.is_declared_global() and s.is_assigned()}
                used = {s.get_name() for t in every for s in t.get_symbols() if s.is_global() and s.is_referenced()}
                used |= {s.get_name() for s in module.get_symbols() if s.is_referenced()}
                with self.subTest(file=str(path.relative_to(root))):
                    self.assertEqual(sorted(used - known), [])


if __name__ == "__main__":
    unittest.main()
