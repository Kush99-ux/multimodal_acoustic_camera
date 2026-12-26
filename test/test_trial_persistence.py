"""C-24: run-ID reservation, truthful save states and crash recovery.

Temporary folders and databases only.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import sqlite3
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from demo.data import recover_runs, run_journal
from demo.data.database import ExperimentDatabase
from demo.data.repository import ExperimentRepository
from demo.data.run_journal import RunJournal

_ROOT = Path(__file__).resolve().parents[1]
_core_package = types.ModuleType("demo.core")
_core_package.__path__ = [str(_ROOT / "demo" / "core")]
with patch.dict(sys.modules, {"demo.core": _core_package}):
    manager_module = importlib.import_module("demo.core.experiment_manager")

WAIT = 5.0


def _load_panels():
    """Panel modules without demo.panels/__init__ side effects."""
    package = types.ModuleType("demo.panels")
    package.__path__ = [str(_ROOT / "demo" / "panels")]
    with patch.dict(sys.modules, {"demo.panels": package, "demo.core": _core_package}):
        return (
            importlib.import_module("demo.panels.horizontal_panel"),
            importlib.import_module("demo.panels.vertical_panel"),
        )


class TrialPersistenceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)
        self.db_path = self.folder / "experiments.db"
        self.runs = self.folder / "runs"
        self.repo = ExperimentRepository(ExperimentDatabase(str(self.db_path)))
        self.sequence = 0
        self.output = io.StringIO()
        redirect = contextlib.redirect_stdout(self.output)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)
        self.manager = self.make_manager()

    def make_manager(self, repo=None):
        manager = manager_module.ExperimentManager(
            repo or self.repo, session_id="SES-TEST", data_dir=str(self.folder))
        self.addCleanup(manager.shutdown, 2.0)
        return manager

    def trial(self, manager=None, test_type="horizontal", label="LEFT", frames=2, **telemetry):
        manager = manager or self.manager
        manager.start_trial(test_type, label, target_frames=frames)
        image = np.full((16, 16, 3), 80, np.uint8)
        record = None
        for _ in range(frames):
            self.sequence += 1
            _done, record = manager.add_frame({
                "localization_sequence_id": self.sequence, "peak_direction_available": True,
                "azimuth_deg": 100.0, "elevation_deg": -5.0, **telemetry,
            }, raw_image=image, overlaid_image=image, heatmap=np.ones((3, 3)))
        return record

    def wait_final(self, run_id, manager=None):
        manager = manager or self.manager
        deadline = time.monotonic() + WAIT
        while time.monotonic() < deadline:
            receipt = manager.save_receipt(run_id)
            if receipt is not None and receipt.final:
                return receipt
            time.sleep(0.005)
        self.fail(f"{run_id} did not reach a final state")

    def block_insert(self, manager=None):
        manager = manager or self.manager
        entered, release = threading.Event(), threading.Event()
        original = manager.repo.insert_experiment

        def slow(*args):
            entered.set()
            release.wait(WAIT)
            return original(*args)

        self.addCleanup(release.set)
        patcher = patch.object(manager.repo, "insert_experiment", slow)
        patcher.start()
        self.addCleanup(patcher.stop)
        return entered, release

    # -- states ---------------------------------------------------------

    def test_saved_only_after_the_database_commit(self):
        entered, release = self.block_insert()
        record = self.trial()
        self.assertTrue(entered.wait(WAIT))
        self.assertEqual(self.manager.save_receipt(record.run_id).state, "queued")
        self.assertIsNone(self.manager.last_saved_experiment)
        self.assertEqual(self.manager.poll_save_results(), [])
        self.assertNotIn("committed", self.output.getvalue())
        release.set()
        self.assertEqual(self.wait_final(record.run_id).state, "saved")
        self.assertIs(self.manager.last_saved_experiment, record)
        self.assertEqual([r.run_id for r in self.manager.poll_save_results()], [record.run_id])
        self.assertEqual(self.manager.poll_save_results(), [])
        self.assertEqual(len(self.repo.get_artifacts_for_run(record.run_id)), 5)
        self.assertEqual(
            {p.name for p in (self.runs / record.run_id).iterdir()},
            {"summary.json", "representative.jpg", "overlay.jpg", "telemetry.json", "heatmap.npy"})
        self.assertEqual(self.manager.journal.entries()[0]["state"], "committed")

    def test_failed_transaction_is_failed_and_never_overwritten_later(self):
        with patch.object(self.repo, "insert_experiment", side_effect=sqlite3.OperationalError("locked")):
            first = self.trial()
            receipt = self.wait_final(first.run_id)
        self.assertEqual(receipt.state, "failed")
        self.assertIsNone(self.manager.last_saved_experiment)
        evidence = (self.runs / first.run_id / "summary.json").read_bytes()
        second = self.trial(label="RIGHT")
        self.assertEqual(self.wait_final(second.run_id).state, "saved")
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual((self.runs / first.run_id / "summary.json").read_bytes(), evidence)
        self.assertIsNone(self.repo.get_experiment_by_run_id(first.run_id))

    def test_unwritten_image_is_missing_and_not_registered(self):
        cv2 = manager_module.write_jpeg.__globals__["cv2"]
        with patch.object(cv2, "imencode", return_value=(False, None)):
            record = self.trial()
            receipt = self.wait_final(record.run_id)
        self.assertEqual(receipt.state, "saved_with_missing_files")
        self.assertEqual(set(receipt.missing_files), {"representative.jpg", "overlay.jpg"})
        types_ = {a.artifact_type for a in self.repo.get_artifacts_for_run(record.run_id)}
        self.assertEqual(types_, {"summary", "telemetry", "heatmap"})

    def test_files_that_cannot_be_published_are_not_registered(self):
        with patch.object(manager_module, "rename_with_retry", side_effect=PermissionError):
            record = self.trial()
            receipt = self.wait_final(record.run_id)
        self.assertEqual(receipt.state, "saved_with_missing_files")
        self.assertEqual(self.repo.get_artifacts_for_run(record.run_id), [])
        self.assertFalse((self.runs / record.run_id).exists())
        self.assertTrue((self.runs / ".staging" / record.run_id / "summary.json").is_file())

    def test_error_after_a_successful_commit_is_still_saved(self):
        original = self.repo.insert_experiment

        def commit_then_fail(*args):
            original(*args)
            raise sqlite3.OperationalError("late error")

        with patch.object(self.repo, "insert_experiment", commit_then_fail):
            record = self.trial()
            self.assertEqual(self.wait_final(record.run_id).state, "saved")
        self.assertIsNotNone(record.id)

    def test_full_queue_is_a_failed_save(self):
        entered, release = self.block_insert()
        self.trial(frames=1)
        self.assertTrue(entered.wait(WAIT))
        records = [self.trial(frames=1) for _ in range(17)]
        dropped = records[-1]
        receipt = self.manager.save_receipt(dropped.run_id)
        self.assertEqual(receipt.state, "failed")
        self.assertIn("queue full", receipt.describe())
        self.assertIsNone(self.manager.last_saved_experiment)
        release.set()
        self.assertEqual(self.wait_final(records[-2].run_id).state, "saved")
        self.assertIsNot(self.manager.last_saved_experiment, dropped)
        self.assertIsNone(self.repo.get_experiment_by_run_id(dropped.run_id))

    def test_unavailable_reservation_is_a_failed_save(self):
        with patch.object(self.manager.journal, "reserve", side_effect=PermissionError):
            record = self.trial()
        self.assertEqual(self.manager.save_receipt(record.run_id).state, "failed")
        self.assertEqual(self.repo.get_all_experiments(), [])

    def test_shutdown_is_bounded_and_names_unconfirmed_trials(self):
        entered, _release = self.block_insert()
        record = self.trial()
        self.assertTrue(entered.wait(WAIT))
        started = time.perf_counter()
        pending = self.manager.shutdown(timeout=0.1)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(len(pending), 1)
        self.assertIn(record.run_id, pending[0])

    def test_shutdown_saves_everything_queued(self):
        records = [self.trial(frames=1) for _ in range(8)]
        self.assertEqual(self.manager.shutdown(timeout=10.0), [])
        self.assertEqual(
            {r.run_id for r in self.repo.get_all_experiments()}, {r.run_id for r in records})

    # -- reservation ------------------------------------------------------

    def test_reservation_skips_database_folders_and_earlier_reservations(self):
        (self.runs / "H-041").mkdir(parents=True)
        journal = RunJournal(str(self.runs))
        self.assertEqual(journal.reserve("H", 7), "H-042")
        self.assertEqual(journal.reserve("H", 99), "H-100")
        self.assertEqual(journal.reserve("V", 3), "V-004")

    def test_exclusive_creation_decides_when_the_scan_is_stale(self):
        journals = [RunJournal(str(self.runs)) for _ in range(8)]
        for journal in journals:
            journal._highest_known = lambda _prefix: 0  # every caller believes H-001 is free
        barrier, results, lock = threading.Barrier(8), [], threading.Lock()

        def reserve(journal):
            barrier.wait()
            for _ in range(10):
                run_id = journal.reserve("H")
                with lock:
                    results.append(run_id)

        threads = [threading.Thread(target=reserve, args=(journal,)) for journal in journals]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(len(results), 80)
        self.assertEqual(len(set(results)), 80)

    def test_separate_processes_never_share_an_id(self):
        code = (
            "import sys\nfrom demo.data.run_journal import RunJournal\n"
            "j = RunJournal(sys.argv[1])\n"
            "print(' '.join(j.reserve('H') for _ in range(15)))\n"
        )
        processes = [
            subprocess.Popen([sys.executable, "-c", code, str(self.runs)], cwd=_ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for _ in range(3)
        ]
        results = []
        for process in processes:
            out, error = process.communicate(timeout=60)
            self.assertEqual(process.returncode, 0, error)
            results += out.split()
        self.assertEqual(len(results), 45)
        self.assertEqual(len(set(results)), 45)

    def test_two_managers_on_one_folder_get_different_ids(self):
        other = self.make_manager(ExperimentRepository(ExperimentDatabase(str(self.db_path))))
        a, b = self.trial(), self.trial(other)
        self.assertNotEqual(a.run_id, b.run_id)
        self.assertEqual(self.wait_final(a.run_id).state, "saved")
        self.assertEqual(self.wait_final(b.run_id, other).state, "saved")

    # -- crash recovery -----------------------------------------------------

    def crash(self, target, name):
        """End the saver thread abruptly at one point, as a crash would."""
        with patch.object(target, name, side_effect=SystemExit):
            record = self.trial()
            self.manager._worker_thread.join(WAIT)
        self.assertFalse(self.manager._worker_thread.is_alive())
        return record

    def recover(self, *arguments):
        return recover_runs.main(
            ["--database", str(self.db_path), "--runs-dir", str(self.runs), *arguments])

    def check_recovery(self, record):
        self.assertIsNone(self.repo.get_experiment_by_run_id(record.run_id))
        restarted = self.make_manager()
        deadline = time.monotonic() + WAIT
        while "not in the database" not in self.output.getvalue() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIn("1 earlier trial(s) are not in the database", self.output.getvalue())
        following = self.trial(restarted)
        self.assertNotEqual(following.run_id, record.run_id)
        self.assertEqual(self.wait_final(following.run_id, restarted).state, "saved")

        self.assertEqual(self.recover(), 0)  # lists only
        self.assertIsNone(self.repo.get_experiment_by_run_id(record.run_id))
        self.assertEqual(self.recover("--apply"), 0)
        stored = self.repo.get_experiment_by_run_id(record.run_id)
        self.assertEqual(stored.timestamp, record.timestamp)
        self.assertEqual(len(self.repo.get_artifacts_for_run(record.run_id)), 5)
        self.assertTrue((self.runs / record.run_id / "overlay.jpg").is_file())
        self.assertEqual(len(self.repo.get_all_experiments()), 2)
        self.assertEqual(self.recover("--apply"), 0)
        self.assertEqual(len(self.repo.get_all_experiments()), 2)

    def test_crash_between_publication_and_commit_is_recoverable(self):
        record = self.crash(self.repo, "insert_experiment")
        self.assertTrue((self.runs / record.run_id).is_dir())
        self.assertEqual(self.manager.journal.entries()[0]["state"], run_journal.PUBLISHED)
        self.check_recovery(record)

    def test_crash_before_publication_is_recoverable(self):
        record = self.crash(manager_module, "rename_with_retry")
        self.assertFalse((self.runs / record.run_id).exists())
        self.assertEqual(self.manager.journal.entries()[0]["state"], run_journal.PREPARED)
        self.check_recovery(record)

    def test_crash_after_commit_is_not_reported_as_missing(self):
        original = self.manager.journal.write

        def crash_on_commit(run_id, state, **fields):
            if state == run_journal.COMMITTED:
                raise SystemExit
            original(run_id, state, **fields)

        with patch.object(self.manager.journal, "write", crash_on_commit):
            record = self.trial()
            self.manager._worker_thread.join(WAIT)
        self.assertIsNotNone(self.repo.get_experiment_by_run_id(record.run_id))
        self.assertEqual(recover_runs.find_unrecorded(self.manager.journal, str(self.db_path)), [])

    def test_recovery_never_creates_a_database(self):
        missing = self.folder / "other.db"
        self.assertEqual(recover_runs.main(
            ["--database", str(missing), "--runs-dir", str(self.runs), "--apply"]), 1)
        self.assertFalse(missing.exists())

    # -- metadata, import and panels ----------------------------------------

    def test_camera_projection_is_recorded_per_source(self):
        fields = dict(camera_fov_h_deg=50.0, camera_fov_v_deg=37.5)
        self.manager.start_trial("horizontal", "LEFT", target_frames=3)
        record = None
        for n, (source, status) in enumerate(
            (("esp32", "configured"), ("mobile", "unconfigured"), ("mobile", "unconfigured")), 1
        ):
            _done, record = self.manager.add_frame({
                "localization_sequence_id": n, "peak_direction_available": True,
                "azimuth_deg": 90.0, "elevation_deg": 0.0,
                "camera_source_id": source, "camera_fov_status": status, **fields,
            })
        projections = json.loads(record.config_metadata)["camera_projection"]
        self.assertEqual([(p["source_id"], p["fov_status"]) for p in projections],
                         [("esp32", "configured"), ("mobile", "unconfigured")])
        self.assertEqual(projections[0]["fov_h_deg"], 50.0)

    def test_import_keeps_unavailable_synchronization_unavailable(self):
        path = self.folder / "import.json"
        path.write_text(json.dumps([
            {"run_id": "H-900", "sync_percentage": None, "median_timestamp_difference_ms": None,
             "max_timestamp_difference_ms": None},
            {"run_id": "H-901"},
            {"run_id": "H-902", "sync_percentage": 0.0, "median_timestamp_difference_ms": 0.0},
        ]), encoding="utf-8")
        self.assertEqual(self.repo.import_json(str(path)), 3)
        for run_id in ("H-900", "H-901"):
            stored = self.repo.get_experiment_by_run_id(run_id)
            self.assertIsNone(stored.sync_percentage)
            self.assertIsNone(stored.median_timestamp_difference_ms)
        self.assertEqual(self.repo.get_experiment_by_run_id("H-902").sync_percentage, 0.0)

    def test_panels_show_real_progress_and_storage_state(self):
        for module, name, label in zip(
            _load_panels(), ("HorizontalTestPanel", "VerticalTestPanel"),
            ("LEFT", "ABOVE"),
        ):
            with self.subTest(panel=name):
                panel = getattr(module, name)(
                    0, 0, 1200, 700, output_dir=str(self.folder), experiment_manager=self.manager)
                panel.selected_pos = label
                panel.start_test()
                texts = []
                canvas = np.zeros((720, 1280, 3), np.uint8)
                telemetry = {"peak_direction_available": True, "azimuth_deg": 90.0, "elevation_deg": 5.0}

                def drawn():
                    texts.clear()
                    with patch.object(module.cv2, "putText", lambda _c, text, *_a, **_k: texts.append(text)):
                        panel.render(canvas, telemetry)
                    return " ".join(texts)

                result = None
                for n in range(20):
                    self.sequence += 1
                    result = panel.update_frame({**telemetry, "localization_sequence_id": self.sequence})
                    if n == 4:
                        self.assertIn("RECORDING (5/20)", drawn())
                        if name == "VerticalTestPanel":
                            panel.selected_pos = "BELOW"  # another tab while collecting
                self.assertIsNotNone(result)
                self.assertIsNone(result.pixel_error)
                self.assertIsNotNone(panel.last_results[label])
                panel.selected_pos = label
                self.wait_final(result.run_id)
                self.assertIn("Saved to database", drawn())
                self.manager._fail(result.run_id, "test")
                self.assertIn("NOT SAVED (test)", drawn())
        self.assertNotIn("SUCCESS", self.output.getvalue())

    def test_fallback_file_failure_is_shown_and_not_raised(self):
        module = _load_panels()[0]
        panel = module.HorizontalTestPanel(0, 0, 1200, 700, output_dir=str(self.folder))
        panel.start_test()
        with patch.object(module, "write_json", Mock(side_effect=OSError("disk full"))):
            for n in range(1, 21):
                panel.update_frame({
                    "localization_sequence_id": n, "peak_direction_available": True,
                    "azimuth_deg": 100.0, "elevation_deg": 0.0})
        self.assertIn("NOT SAVED", panel.last_results["LEFT"]["save_text"])


if __name__ == "__main__":
    unittest.main()
