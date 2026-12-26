"""C-31 persistence start-up failure handling and panel duplicate counting.

Uses injected/failing factories and temporary databases only; never opens
data/experiments.db and never imports the live application.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_bootstrap = _load("_phase1_bootstrap", _ROOT / "demo" / "data" / "bootstrap.py")
open_persistence = _bootstrap.open_persistence

# demo/panels/__init__.py imports every panel (one of them pulls in the live
# runner); load only the panels under test.
_panels_package = types.ModuleType("demo.panels")
_panels_package.__path__ = [str(_ROOT / "demo" / "panels")]
with patch.dict(sys.modules, {"demo.panels": _panels_package}):
    _validation = _load("_phase1_validation_panel", _ROOT / "demo" / "panels" / "validation_panel.py")
    _horizontal = _load("_phase1_horizontal_panel", _ROOT / "demo" / "panels" / "horizontal_panel.py")
    _vertical = _load("_phase1_vertical_panel", _ROOT / "demo" / "panels" / "vertical_panel.py")
    from demo.data.database import ExperimentDatabase
    from demo.data.repository import ExperimentRepository


def _context(**overrides):
    log = Mock()
    kwargs = dict(
        session_id="SES-TEST",
        mode="HARDWARE",
        notes="test",
        database_factory=Mock(return_value=object()),
        repository_factory=Mock(return_value=Mock()),
        migrate=Mock(),
        manager_factory=Mock(return_value=object()),
        log=log,
    )
    kwargs.update(overrides)
    return open_persistence(**kwargs), kwargs


class PersistenceBootstrapTests(unittest.TestCase):
    def test_database_failure_continues_without_persistence(self):
        context, kwargs = _context(database_factory=Mock(side_effect=PermissionError("locked")))
        self.assertIsNone(context.database)
        self.assertIsNone(context.repository)
        self.assertIsNone(context.experiment_manager)
        self.assertEqual(context.describe_error(), "database: PermissionError")
        kwargs["repository_factory"].assert_not_called()
        kwargs["manager_factory"].assert_not_called()

    def test_repository_or_migration_failure_continues_without_persistence(self):
        context, kwargs = _context(migrate=Mock(side_effect=RuntimeError("bad schema")))
        self.assertIsNone(context.repository)
        self.assertEqual(context.failed_stage, "repository")
        kwargs["manager_factory"].assert_not_called()

    def test_manager_failure_keeps_repository_for_viewing(self):
        context, _kwargs = _context(manager_factory=Mock(side_effect=OSError("runs dir")))
        self.assertTrue(context.repository_available)
        self.assertFalse(context.trials_available)
        self.assertEqual(context.describe_error(), "experiment_manager: OSError")

    def test_session_row_failure_is_not_fatal(self):
        repository = Mock()
        repository.start_session.side_effect = RuntimeError("locked")
        context, _kwargs = _context(repository_factory=Mock(return_value=repository))
        self.assertTrue(context.trials_available)
        self.assertIsNone(context.error_type)

    def test_success_with_a_temporary_database(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            db_path = os.path.join(directory, "experiments.db")
            manager = object()
            context, _kwargs = _context(
                database_factory=lambda: ExperimentDatabase(db_path),
                repository_factory=ExperimentRepository,
                migrate=Mock(),
                manager_factory=Mock(return_value=manager),
            )
            self.assertIs(context.experiment_manager, manager)
            self.assertTrue(context.repository.db.db_path.startswith(directory))
            self.assertIsNone(context.describe_error())


class ValidationPanelPersistenceTests(unittest.TestCase):
    def test_reported_failure_does_not_open_a_second_database(self):
        with patch.object(_validation, "ExperimentRepository", side_effect=AssertionError("opened DB")), \
             patch.object(_validation, "migrate_historical_records", side_effect=AssertionError("migrated")):
            panel = _validation.ValidationPanel(
                0, 0, 1580, 800, repository=None, persistence_error="database: PermissionError"
            )
        self.assertIsNone(panel.repository)
        canvas = np.zeros((900, 1600, 3), dtype=np.uint8)
        panel.render(canvas, {})  # must not raise

    def test_default_construction_is_unchanged(self):
        repository = Mock()
        with patch.object(_validation, "ExperimentRepository", return_value=repository) as factory, \
             patch.object(_validation, "migrate_historical_records") as migrate:
            panel = _validation.ValidationPanel(0, 0, 1580, 800)
        factory.assert_called_once_with()
        migrate.assert_called_once_with(repository)
        self.assertIs(panel.repository, repository)


class PanelDuplicateCountTests(unittest.TestCase):
    """Fallback (no experiment manager) collection counts each localization once."""

    @staticmethod
    def _telemetry(sequence_id):
        return {
            "localization_sequence_id": sequence_id,
            "peak_direction_available": True,
            "azimuth_deg": 100.0,
            "elevation_deg": -4.0,
        }

    def test_horizontal_and_vertical_panels_ignore_republished_snapshots(self):
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for module, cls in ((_horizontal, "HorizontalTestPanel"), (_vertical, "VerticalTestPanel")):
                with self.subTest(panel=cls):
                    panel = getattr(module, cls)(
                        0, 0, 1580, 800, output_dir=directory, experiment_manager=None
                    )
                    panel.start_test()
                    panel.update_frame(self._telemetry(7))
                    panel.update_frame(self._telemetry(7))   # republished
                    panel.update_frame(self._telemetry(None))  # no localization
                    self.assertEqual(len(panel.collected_az), 1)
                    panel.update_frame(self._telemetry(8))
                    self.assertEqual(len(panel.collected_az), 2)


if __name__ == "__main__":
    unittest.main()
