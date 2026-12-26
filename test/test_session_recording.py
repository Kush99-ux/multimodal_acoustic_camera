"""C-15: bounded, crash-safe session and diagnostic recording.

Temporary folders only; no settings, devices, window or project data.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from demo.recording import atomic_files, jsonl_writer, session_reader
from demo.recording.jsonl_writer import JsonlWriter

_ROOT = Path(__file__).resolve().parents[1]
_core_package = types.ModuleType("demo.core")
_core_package.__path__ = [str(_ROOT / "demo" / "core")]
with patch.dict(sys.modules, {"demo.core": _core_package}):
    logger_module = importlib.import_module("demo.core.logger")
    recorder_module = importlib.import_module("demo.core.diagnostic_recorder")

WAIT = 5.0


class _Blocker:
    """A convert function that holds the writer thread until released."""

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, item):
        self.entered.set()
        self.release.wait(WAIT)
        return item


class RecordingTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)

    def writer(self, name="r.jsonl", **kwargs):
        kwargs.setdefault("header", {"record_type": "session_header"})
        kwargs.setdefault("footer", lambda status: {
            "record_type": "session_footer", "complete": True,
            "record_count": status["record_count"],
        })
        return JsonlWriter(str(self.folder / name), **kwargs)

    def names(self):
        return sorted(path.name for path in self.folder.iterdir())


class JsonlWriterTests(RecordingTestCase):
    def test_final_name_appears_only_when_complete(self):
        blocker = _Blocker()
        writer = self.writer(convert=blocker)
        writer.put({"record_type": "frame", "telemetry": {"n": 1}})
        self.assertTrue(blocker.entered.wait(WAIT))
        self.assertEqual(self.names(), ["r.jsonl.partial"])
        writer.request_stop()
        self.assertEqual(writer.status()["state"], jsonl_writer.FINALIZING)
        self.assertFalse(writer.put({}))
        blocker.release.set()
        self.assertTrue(writer.wait(WAIT))
        self.assertEqual(writer.status()["state"], jsonl_writer.SAVED)
        self.assertEqual(self.names(), ["r.jsonl"])
        session = session_reader.read_session(self.folder / "r.jsonl")
        self.assertTrue(session.complete)
        self.assertEqual(session.frames, [{"telemetry": {"n": 1}}])

    def test_full_queue_drops_and_counts_without_waiting(self):
        blocker = _Blocker()
        writer = self.writer(convert=blocker, capacity=2)
        writer.put({"n": 0})
        self.assertTrue(blocker.entered.wait(WAIT))
        started = time.perf_counter()
        accepted = [writer.put({"n": n}) for n in range(1, 101)]
        writer.request_stop()  # must not need queue space either
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertEqual(sum(accepted), 2)
        blocker.release.set()
        self.assertTrue(writer.wait(WAIT))
        status = writer.status()
        self.assertEqual((status["record_count"], status["dropped_record_count"]), (3, 98))

    def test_disk_failure_keeps_the_partial_file(self):
        writer = self.writer()
        original, calls = writer._write, []

        def failing(output, data):
            calls.append(data)
            if len(calls) > 2:
                raise OSError("no space left")
            original(output, data)

        writer._write = failing
        for n in range(5):
            writer.put({"record_type": "frame", "n": n})
        self.assertTrue(writer.wait(WAIT))
        status = writer.status()
        self.assertEqual(status["state"], jsonl_writer.FAILED)
        self.assertEqual(status["error_type"], "OSError")
        self.assertEqual(status["stop_reason"], "write_error")
        self.assertTrue(status["path"].endswith(".partial"))
        self.assertFalse(writer.put({}))
        self.assertEqual(self.names(), ["r.jsonl.partial"])

    def test_rename_failure_is_reported_as_failed(self):
        with patch.object(jsonl_writer, "rename_with_retry", side_effect=PermissionError):
            writer = self.writer()
            writer.request_stop()
            self.assertTrue(writer.wait(WAIT))
        self.assertEqual(writer.status()["state"], jsonl_writer.FAILED)
        self.assertEqual(self.names(), ["r.jsonl.partial"])

    def test_existing_recording_is_never_replaced(self):
        (self.folder / "r.jsonl").write_text("keep", encoding="utf-8")
        writer = self.writer()
        writer.request_stop()
        self.assertTrue(writer.wait(WAIT))
        self.assertEqual(writer.status()["state"], jsonl_writer.FAILED)
        self.assertEqual((self.folder / "r.jsonl").read_text(encoding="utf-8"), "keep")

    def test_size_limit_finalizes_below_the_limit_and_is_reported(self):
        limit = 6000
        writer = self.writer(max_bytes=limit, capacity=1000)
        for n in range(500):
            writer.put({"record_type": "frame", "text": "x" * 100, "n": n})
        self.assertTrue(writer.wait(WAIT))
        status = writer.status()
        self.assertEqual((status["state"], status["stop_reason"]), ("saved", "size_limit"))
        self.assertGreater(status["record_count"], 10)
        self.assertLessEqual((self.folder / "r.jsonl").stat().st_size, limit)
        self.assertFalse(writer.accepting)

    def test_unserializable_record_does_not_end_the_recording(self):
        writer = self.writer()
        writer.put({"record_type": "frame", "bad": object()})
        writer.put({"record_type": "frame", "n": 1})
        writer.request_stop()
        self.assertTrue(writer.wait(WAIT))
        status = writer.status()
        self.assertEqual(status["state"], "saved")
        self.assertEqual((status["record_count"], status["conversion_error_count"]), (1, 1))

    def test_rename_is_retried_while_the_file_is_in_use(self):
        source, target = self.folder / "a", self.folder / "b"
        source.write_text("x", encoding="utf-8")
        real, waits = atomic_files.os.rename, []

        def busy(a, b):
            if len(waits) < 2:
                raise PermissionError
            real(a, b)

        with patch.object(atomic_files.os, "rename", busy):
            atomic_files.rename_with_retry(str(source), str(target), replace=False, sleep=waits.append)
        self.assertEqual(len(waits), 2)
        self.assertTrue(target.exists())


class RecoveryTests(RecordingTestCase):
    def partial(self):
        path = self.folder / "session_x.jsonl.partial"
        path.write_bytes(
            b'{"record_type":"session_header","schema_version":2}\n'
            b'{"record_type":"frame","n":1}\n'
            b'\x00\x00garbage\n'
            b'{"record_type":"frame","n":2}\n'
            b'{"record_type":"frame","n":3'
        )
        return path

    def test_complete_records_are_recovered_and_the_original_is_untouched(self):
        path = self.partial()
        before = path.read_bytes()
        result = session_reader.recover_partial(path)
        self.assertEqual((result.record_count, result.invalid_line_count), (2, 2))
        self.assertEqual(path.read_bytes(), before)
        session = session_reader.read_session(result.output_path)
        self.assertEqual([frame["n"] for frame in session.frames], [1, 2])
        self.assertFalse(session.complete)
        self.assertTrue(session.footer["recovered"])
        with self.assertRaises(FileExistsError):
            session_reader.recover_partial(path)

    def test_complete_last_record_without_newline_is_recovered(self):
        path = self.folder / "s.jsonl.partial"
        path.write_bytes(b'{"record_type":"frame","n":1}\n{"record_type":"frame","n":2}')
        result = session_reader.recover_partial(path)
        self.assertEqual((result.record_count, result.invalid_line_count), (2, 0))
        session = session_reader.read_session(result.output_path)
        self.assertEqual([frame["n"] for frame in session.frames], [1, 2])
        self.assertEqual(session.invalid_line_count, 0)

    def test_output_can_not_alias_the_original(self):
        path = self.partial()
        before = path.read_bytes()
        with self.assertRaises(ValueError):
            session_reader.recover_partial(path, self.folder / "session_x.jsonl")
        self.assertEqual(path.read_bytes(), before)

    def test_killed_process_leaves_a_recoverable_file(self):
        target = self.folder / "session_kill.jsonl"
        code = (
            "import os, sys, time\n"
            "from demo.recording.jsonl_writer import JsonlWriter\n"
            "w = JsonlWriter(sys.argv[1], header={'record_type': 'session_header'},"
            " footer=lambda s: {}, flush_interval_sec=0.0)\n"
            "[w.put({'record_type': 'frame', 'n': n}) for n in range(20)]\n"
            "t = time.time()\n"
            "while w.status()['record_count'] < 20 and time.time() - t < 5: time.sleep(0.01)\n"
            "time.sleep(0.2)\n"
            "os._exit(9)\n"
        )
        process = subprocess.run(
            [sys.executable, "-c", code, str(target)], cwd=_ROOT, timeout=60, capture_output=True,
        )
        self.assertEqual(process.returncode, 9, process.stderr)
        self.assertFalse(target.exists())
        result = session_reader.recover_partial(str(target) + ".partial")
        self.assertEqual(result.record_count, 20)

    def test_command_line_recovery_and_failure_codes(self):
        path = self.partial()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(session_reader.main([str(path)]), 0)
            self.assertEqual(session_reader.main([str(path)]), 1)

    def test_older_single_document_recordings_remain_readable(self):
        path = self.folder / "session_old.json"
        path.write_text(json.dumps({"total_frames": 1, "frames": [{"a": 1}]}), encoding="utf-8")
        session = session_reader.read_session(path)
        self.assertEqual((session.schema_version, session.frames), (1, [{"a": 1}]))


class SessionLoggerTests(RecordingTestCase):
    def logger(self, **kwargs):
        logger = logger_module.DemoLogger(str(self.folder), **kwargs)
        self.addCleanup(logger.close_session, 1.0)
        return logger

    def test_round_trip_with_numpy_and_unavailable_values(self):
        logger = self.logger()
        self.assertFalse(logger.record_frame({}))
        path = logger.start_session()
        telemetry = {"az": np.float32(1.5), "nan": float("nan"), "none": None, "a": np.arange(2)}
        self.assertTrue(logger.record_frame(telemetry))
        telemetry["az"] = 99.0  # the caller may reuse its dict
        self.assertEqual(logger.stop_session(), path)
        self.assertFalse(logger.recording_session)
        self.assertTrue(logger._session.wait(WAIT))
        result = logger.poll_session_result()
        self.assertEqual((result["state"], result["record_count"]), ("saved", 1))
        self.assertIsNone(logger.poll_session_result())
        session = session_reader.read_session(path)
        self.assertEqual(
            session.frames[0]["telemetry"], {"az": 1.5, "nan": None, "none": None, "a": [0, 1]})
        self.assertEqual(session.footer["stop_reason"], "user")

    def test_stop_and_shutdown_are_bounded_when_the_disk_is_stuck(self):
        blocker = _Blocker()
        logger = self.logger()
        with patch.object(logger, "_session_row", blocker):
            logger.start_session()
        logger.record_frame({"n": 1})
        self.assertTrue(blocker.entered.wait(WAIT))
        started = time.perf_counter()
        logger.stop_session()
        self.assertLess(time.perf_counter() - started, 0.3)
        with self.assertRaises(RuntimeError):
            logger.start_session()
        status = logger.close_session(timeout=0.1)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(status["state"], "finalizing")
        self.assertEqual([p for p in self.names() if p.endswith(".jsonl")], [])
        self.assertTrue(self.names()[0].endswith(".partial"))
        blocker.release.set()

    def test_shutdown_during_recording_finalizes(self):
        logger = self.logger()
        path = logger.start_session()
        for n in range(50):
            logger.record_frame({"n": n})
        status = logger.close_session(timeout=WAIT)
        self.assertEqual((status["state"], status["stop_reason"]), ("saved", "shutdown"))
        self.assertEqual(len(session_reader.read_session(path).frames), 50)
        self.assertIsNone(logger.close_session())

    def test_session_and_diagnostic_failures_are_independent(self):
        logger = self.logger()
        recorder = recorder_module.DiagnosticRecorder(str(self.folder / "diag"))
        trace = recorder.start()
        logger.start_session()
        self.assertIsNot(logger._session, recorder._writer)

        def failing(*_args):
            raise OSError("disk full")

        logger._session._write = failing
        logger.record_frame({"n": 1})
        self.assertTrue(logger._session.wait(WAIT))
        self.assertEqual(logger.poll_session_result()["state"], "failed")
        self.assertTrue(recorder.record_event("runner_iteration", {"runner_iteration_id": 1}))
        self.assertEqual(recorder.stop(), trace)

        trace = recorder.start()
        path = logger.start_session()
        recorder._writer._write = failing
        recorder.record_event("runner_iteration", {"runner_iteration_id": 2})
        self.assertTrue(recorder._writer.wait(WAIT))
        self.assertTrue(logger.record_frame({"n": 2}))
        self.assertEqual(logger.close_session(WAIT)["state"], "saved")
        self.assertEqual(len(session_reader.read_session(path).frames), 1)
        self.assertEqual(recorder.poll_result()["state"], "failed")
        self.assertFalse(Path(trace).exists())

    def test_diagnostic_stop_request_does_not_wait(self):
        recorder = recorder_module.DiagnosticRecorder(str(self.folder), queue_capacity=1)
        blocker = _Blocker()
        path = recorder.start()
        recorder._writer._convert = blocker
        recorder.record_event("runner_iteration", {"runner_iteration_id": 1})
        self.assertTrue(blocker.entered.wait(WAIT))
        started = time.perf_counter()
        recorder.request_stop()
        self.assertLess(time.perf_counter() - started, 0.3)
        with self.assertRaisesRegex(OSError, "still being written"):
            recorder.stop(timeout=0.05)
        blocker.release.set()
        self.assertEqual(recorder.stop(), path)

    def test_snapshot_reports_an_image_that_was_not_written(self):
        logger = self.logger()
        image = np.zeros((8, 8, 3), np.uint8)
        with contextlib.redirect_stdout(io.StringIO()):
            first = json.loads(Path(logger.save_snapshot(image, {"a": 1})).read_text(encoding="utf-8"))
            self.assertIsNone(logger.last_snapshot_image_error)
            self.assertTrue(Path(first["image_path"]).is_file())
            with patch.object(logger_module.cv2, "imencode", return_value=(False, None)):
                second = json.loads(
                    Path(logger.save_snapshot(image, {"a": 2})).read_text(encoding="utf-8"))
        self.assertIsNone(second["image_path"])
        self.assertEqual(logger.last_snapshot_image_error, "OSError")
        self.assertEqual(len(self.names()), 3)  # no name collision, no partial files


if __name__ == "__main__":
    unittest.main()
