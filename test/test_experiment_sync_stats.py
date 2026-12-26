"""ExperimentManager synchronization statistics against a temporary SQLite DB.

Never touches data/experiments.db and never imports the live runner or the
real configuration module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# demo/core/__init__.py imports the live runner (audio, camera, settings).
# Provide a bare package so only logger.py and experiment_manager.py load.
_core_package = types.ModuleType("demo.core")
_core_package.__path__ = [str(_ROOT / "demo" / "core")]
with patch.dict(sys.modules, {"demo.core": _core_package}):
    _load("demo.core.logger", _ROOT / "demo" / "core" / "logger.py")
    _manager_module = _load(
        "_phase0_experiment_manager", _ROOT / "demo" / "core" / "experiment_manager.py"
    )
    from demo.data.database import ExperimentDatabase
    from demo.data.repository import ExperimentRepository

ExperimentManager = _manager_module.ExperimentManager


_SEQUENCE = iter(range(1, 1_000_000))


def _telemetry(sync_delta_ms, *, synchronized=True, camera=True, audio=True, sequence_id=None):
    return {
        # Each call is a new localization unless a sequence ID is given.
        "localization_sequence_id": next(_SEQUENCE) if sequence_id is None else sequence_id,
        "peak_direction_available": True,
        "azimuth_deg": 100.0,
        "elevation_deg": -5.0,
        "sync_delta_ms": sync_delta_ms,
        "synchronized": synchronized,
        "camera_connected": camera,
        "audio_connected": audio,
        "pixel_error_gt": None,
    }


class ExperimentSyncStatisticsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.db_path = os.path.join(self._tmp.name, "experiments.db")
        self.repo = ExperimentRepository(ExperimentDatabase(self.db_path))
        self.manager = ExperimentManager(
            self.repo, session_id="SES-TEST", data_dir=self._tmp.name
        )
        self.addCleanup(self.manager.shutdown, 2.0)

    def _run_trial(self, telemetries):
        self.manager.start_trial("horizontal", "LEFT", target_frames=len(telemetries))
        record = None
        for telemetry in telemetries:
            _finished, record = self.manager.add_frame(telemetry)
        self.assertIsNotNone(record)
        self.manager.shutdown(timeout=5.0)
        return record

    def test_database_is_the_temporary_one(self):
        self.assertTrue(self.repo.db.db_path.startswith(self._tmp.name))

    def test_trial_without_measured_sync_stores_null_not_zero(self):
        record = self._run_trial([_telemetry(None, synchronized=False) for _ in range(3)])
        self.assertIsNone(record.sync_percentage)
        self.assertIsNone(record.median_timestamp_difference_ms)
        self.assertIsNone(record.max_timestamp_difference_ms)

        stored = self.repo.get_experiment_by_run_id(record.run_id)
        self.assertIsNotNone(stored)
        self.assertIsNone(stored.sync_percentage)
        self.assertIsNone(stored.median_timestamp_difference_ms)
        self.assertIsNone(stored.max_timestamp_difference_ms)
        self.assertEqual(json.loads(stored.config_metadata)["sync_measured_frames"], 0)

        summary_path = Path(self._tmp.name) / "runs" / record.run_id / "summary.json"
        frames = json.loads(summary_path.read_text(encoding="utf-8"))["raw_frames"]
        self.assertTrue(all(frame["sync_delta_ms"] is None for frame in frames))
        self.assertTrue(all(frame["synchronized"] is None for frame in frames))

    def test_statistics_use_only_measured_frames(self):
        record = self._run_trial([
            _telemetry(20.0, synchronized=True),
            _telemetry(None, synchronized=False),
            _telemetry(120.0, synchronized=False),
            # A sync value carried on a camera-unavailable snapshot is not a measurement.
            _telemetry(15.0, synchronized=True, camera=False),
        ])
        self.assertAlmostEqual(record.sync_percentage, 50.0)
        self.assertAlmostEqual(record.median_timestamp_difference_ms, 70.0)
        self.assertAlmostEqual(record.max_timestamp_difference_ms, 120.0)
        self.assertEqual(json.loads(record.config_metadata)["sync_measured_frames"], 2)

        stored = self.repo.get_experiment_by_run_id(record.run_id)
        self.assertAlmostEqual(stored.sync_percentage, 50.0)
        self.assertAlmostEqual(stored.max_timestamp_difference_ms, 120.0)

    def test_republished_snapshot_is_not_counted_as_a_new_observation(self):
        self.manager.start_trial("horizontal", "LEFT", target_frames=3)
        first = _telemetry(25.0, sequence_id=501)
        republished = dict(first, camera_connected=False)  # camera-state republication
        self.manager.add_frame(first)
        self.manager.add_frame(republished)
        self.manager.add_frame(dict(first))
        self.assertEqual(len(self.manager.collected_frames), 1)
        self.manager.add_frame(_telemetry(26.0, sequence_id=502))
        self.assertEqual(len(self.manager.collected_frames), 2)
        self.assertTrue(self.manager.is_running())

    def test_snapshot_without_a_localization_is_not_counted(self):
        self.manager.start_trial("vertical", "LEVEL", target_frames=2)
        no_result = _telemetry(25.0)
        no_result["localization_sequence_id"] = None
        self.manager.add_frame(no_result)
        self.assertEqual(self.manager.collected_frames, [])

    def test_missing_synchronized_flag_is_not_assumed_true(self):
        telemetry = _telemetry(30.0)
        del telemetry["synchronized"]
        record = self._run_trial([telemetry])
        self.assertAlmostEqual(record.sync_percentage, 0.0)


if __name__ == "__main__":
    unittest.main()
