"""C-02/C-28: the real GUI loop with a fake window, devices and database.

demo/app.py is loaded with stub settings, runner and data modules. Every
cv2 window function is replaced, so no window opens; nothing reads
config/local_settings.py, opens a device or touches a database.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from . import test_runner_result_freshness as runner_tests
from .pipeline_support import FakeSegmenter, make_runner

_ROOT = Path(__file__).resolve().parents[1]


def _literal_settings():
    """Settings whose value is a literal, read without importing the module."""
    module = types.ModuleType("config.settings")
    tree = ast.parse((_ROOT / "config" / "settings.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            with contextlib.suppress(ValueError):
                setattr(module, node.targets[0].id, ast.literal_eval(node.value))
    module.STREAM_URL = "http://esp32.invalid/stream"
    module.MOBILE_CAMERA_URL = "http://mobile.invalid/video"
    return module


def _package(name, *parts, **attributes):
    module = types.ModuleType(name)
    module.__path__ = [str(_ROOT.joinpath(*parts))]
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _load_app():
    runner_module = types.ModuleType("demo.core.runner")
    runner_module.DemoPipelineRunner = Mock()
    stubs = {
        "config.settings": _literal_settings(),
        "demo.core": _package("demo.core", "demo", "core"),
        "demo.core.runner": runner_module,
        "demo.data": _package(
            "demo.data", "demo", "data", ExperimentDatabase=Mock(),
            ExperimentRepository=Mock(), migrate_historical_records=Mock()),
    }
    spec = importlib.util.spec_from_file_location("_phase4_app", _ROOT / "demo" / "app.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
        logger = importlib.import_module("demo.core.logger")
    return module, logger


app_module, logger_module = _load_app()


class AppLoopTests(unittest.TestCase):
    def make_app(self, output_dir, **kwargs):
        runner = make_runner(segmenter=FakeSegmenter())
        runner.simulate = True
        runner.sim_image_available = True
        runner._sim_image = np.full((48, 64, 3), 90, np.uint8)
        runner._sim_audio_frames = np.ones((4, 4, 16), np.float32)
        runner.stream_url = "http://esp32.invalid/stream"
        runner.audio = Mock()
        with contextlib.redirect_stdout(io.StringIO()):
            runner.logger = logger_module.DemoLogger(output_dir)
        runner.logger.save_snapshot = Mock(return_value="snapshot.json")
        persistence = types.SimpleNamespace(
            database=None, repository=None, experiment_manager=None,
            describe_error=lambda: "test",
        )

        def audio_frame(data, timestamp, frame_id):
            frame = runner_tests._audio_frame(frame_id)
            frame.data, frame.timestamp = data, timestamp
            return frame

        for target, name, value in (
            (app_module, "DemoPipelineRunner", Mock(return_value=runner)),
            (app_module, "open_persistence", Mock(return_value=persistence)),
            (runner_tests._runner_module, "AudioFrame", audio_frame),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return app_module.ProfessorDemoApp(simulate=True, output_dir=output_dir, **kwargs), runner

    def run_windowed(self, app, keys):
        """Feed one key per shown frame; return images passed to imshow."""
        shown, pending = [], list(keys)
        ready = [False]

        def imshow(_name, image):
            shown.append(image)
            ready[0] = True

        def wait_key(delay):
            self.assertTrue(1 <= delay <= 10)
            if ready[0] and pending:
                ready[0] = False
                key = pending.pop(0)
                return 0xFF if key is None else ord(key)
            return 0xFF

        fakes = dict(
            namedWindow=Mock(), resizeWindow=Mock(), setMouseCallback=Mock(), moveWindow=Mock(),
            destroyAllWindows=Mock(), imshow=imshow, waitKey=wait_key,
            getWindowImageRect=Mock(return_value=(0, 0, 1600, 900)),
        )
        with patch.multiple(app_module.cv2, **fakes), contextlib.redirect_stdout(io.StringIO()) as out:
            app.run()
        self.assertEqual(pending, [])
        self.assertNotIn("error", out.getvalue().lower())
        return shown, out.getvalue()

    def test_every_mode_and_key_runs_and_quits_cleanly(self):
        with TemporaryDirectory() as directory:
            app, runner = self.make_app(directory)
            modes = []
            original = app.compose_frame

            def spy(snapshot, telemetry=None):
                modes.append((app.current_mode, telemetry, snapshot))
                return original(snapshot, telemetry)

            app.compose_frame = spy
            keys = [None] * 4 + list("2345678") + ["p", "1", "p"] + list("yycetvars") + ["q"]
            shown, output = self.run_windowed(app, keys)
        self.assertEqual({mode for mode, _, _ in modes}, set(range(1, 9)))
        self.assertEqual(shown[0].shape, (900, 1600, 3))
        for mode, telemetry, snapshot in modes:
            expected = snapshot.view_telemetry if mode in (1, 3) else snapshot.telemetry
            self.assertEqual(
                telemetry.get("localization_sequence_id"), expected.get("localization_sequence_id"))
        runner.logger.save_snapshot.assert_called_once()
        image, telemetry = runner.logger.save_snapshot.call_args.args
        self.assertEqual(image.shape, (900, 1600, 3))
        self.assertIn("view_camera_frame_id", telemetry)
        runner.audio.stop.assert_called_once()
        self.assertIn("[App] Shutdown complete.", output)
        self.assertNotIn("Shutdown incomplete", output)
        self.assertEqual(app.pipeline.composer_worker.error_count, 0)
        self.assertEqual(app.pipeline.acoustic_worker.error_count, 0)

    def test_recording_is_finalized_when_the_application_closes(self):
        with TemporaryDirectory() as directory:
            app, _runner = self.make_app(directory)
            _shown, output = self.run_windowed(app, [None, "r", None, None, None, "q"])
            recordings = list(Path(directory).glob("session_*"))
            self.assertEqual([path.suffix for path in recordings], [".jsonl"])
            rows = [json.loads(line) for line in recordings[0].read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["record_type"], "session_header")
        self.assertEqual(rows[-1]["stop_reason"], "shutdown")
        self.assertEqual(rows[-1]["record_count"], len(rows) - 2)
        self.assertGreater(len(rows), 2)
        self.assertIn("Session recording SAVED", output)
        self.assertIn("[App] Shutdown complete.", output)

    def test_unfinished_shutdown_work_is_not_reported_as_complete(self):
        with TemporaryDirectory() as directory:
            app, runner = self.make_app(directory, headless_frames=2)
            runner.logger.close_session = Mock(return_value={
                "state": "finalizing", "path": "session_x.jsonl"})
            app.pipeline_shutdown = app.pipeline.shutdown
            app.pipeline.shutdown = lambda: app.pipeline_shutdown() + ["vision worker still running"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                app.run()
        self.assertIn("Shutdown incomplete: vision worker still running", out.getvalue())
        self.assertIn("session_x.jsonl.partial", out.getvalue())
        self.assertIn("2 unfinished item(s)", out.getvalue())
        self.assertNotIn("Shutdown complete", out.getvalue())

    def test_recording_chip_shows_every_state(self):
        for status, expected in (
            ({"state": "idle"}, "IDLE"), ({"state": "recording"}, "[REC]"),
            ({"state": "recording", "dropped_record_count": 1}, "[REC] DROPS"),
            ({"state": "finalizing"}, "SAVING..."), ({"state": "failed"}, "REC FAILED"),
            ({"state": "saved", "stop_reason": "size_limit"}, "REC LIMIT"),
            ({"state": "saved", "stop_reason": "user"}, "IDLE"),
        ):
            self.assertEqual(app_module.recording_chip(status)[0], expected)

    def test_headless_run_finishes_and_presents_live_results(self):
        with TemporaryDirectory() as directory:
            app, runner = self.make_app(directory, headless_frames=12)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                app.run()
        self.assertIn("Completed 12 frames", out.getvalue())
        snapshot = app.pipeline.latest_snapshot()
        self.assertIsNotNone(snapshot.telemetry["localization_sequence_id"])
        self.assertTrue(runner.segmenter.calls)
        runner.audio.stop.assert_called_once()

    def test_devices_are_released_when_the_pipeline_fails_to_start(self):
        with TemporaryDirectory() as directory:
            app, runner = self.make_app(directory, headless_frames=1)
            app.pipeline.start = Mock(side_effect=RuntimeError("can't start new thread"))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
                app.run()
        runner.audio.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
