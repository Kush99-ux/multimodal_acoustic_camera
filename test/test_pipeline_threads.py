"""C-02/C-13: thread independence, races, failures and shutdown.

Real worker threads with fake devices, synchronized by events. No audio
device, camera, YOLO model, GUI or database is used.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import threading
import time
import unittest
from pathlib import Path

from .pipeline_support import (
    WAIT, AcousticResult, FakeAudio, FakeCamera, FakeSegmenter, FakeSupervisor,
    Recorder, latest_value, make_controller, make_runner, pipeline, valid_metadata,
    wait_until,
)


class LatestValueTests(unittest.TestCase):
    def test_newest_value_wins_and_nothing_is_queued(self):
        slot = latest_value.LatestValue()
        for value in range(1000):
            slot.publish(value)
        self.assertEqual(slot.get(), (1000, 999))
        self.assertEqual(slot.wait_newer(999, 0), (1000, 999))
        self.assertEqual(slot.wait_newer(1000, 0.0), (1000, 999))  # nothing older waits

    def test_two_consumers_both_see_the_value(self):
        slot = latest_value.LatestValue()
        slot.publish("frame")
        self.assertEqual(slot.wait_newer(0, 0)[1], "frame")
        self.assertEqual(slot.wait_newer(0, 0)[1], "frame")

    def test_rejected_update_keeps_value_and_version(self):
        slot = latest_value.LatestValue()
        slot.publish("a")
        self.assertEqual(slot.update(lambda _p, _v: None), (1, False))
        self.assertEqual(slot.get(), (1, "a"))

    def test_waiter_is_released_by_publication_and_by_close(self):
        for action in ("publish", "close"):
            with self.subTest(action=action):
                slot = latest_value.LatestValue()
                results = []
                thread = threading.Thread(target=lambda: results.append(slot.wait_newer(0)))
                thread.start()
                slot.publish("x") if action == "publish" else slot.close()
                thread.join(WAIT)
                self.assertFalse(thread.is_alive())
                self.assertEqual(results[0][1], "x" if action == "publish" else None)


class PipelineCase(unittest.TestCase):
    def launch(self, runner, supervisor=None, **kwargs):
        self.recorder = Recorder()
        self.controller = make_controller(runner, supervisor, self.recorder, **kwargs)
        self.addCleanup(self._cleanup, self.controller, runner)
        self.controller.start()
        return self.controller

    @staticmethod
    def _cleanup(controller, runner):
        release = getattr(runner.segmenter, "release", None)
        if release is not None:
            release.set()
        controller.shutdown(vision_timeout=WAIT)

    def wait_snapshot(self, predicate, message="snapshot"):
        """Wait for a published snapshot that satisfies ``predicate``."""
        slot = self.controller.snapshots
        deadline = time.monotonic() + WAIT
        version, snapshot = slot.get()
        while not predicate(snapshot):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.fail(f"timed out waiting for {message}")
            version, snapshot = slot.wait_newer(version, remaining)
        return snapshot


class IndependenceTests(PipelineCase):
    def test_acoustic_results_continue_while_yolo_is_blocked(self):
        audio, segmenter = FakeAudio(), FakeSegmenter(block=True)
        camera = FakeCamera()
        camera.show(1)
        self.launch(make_runner(audio=audio, segmenter=segmenter), FakeSupervisor(camera))
        self.assertTrue(segmenter.entered.wait(WAIT))
        for frame_id in range(1, 11):
            audio.push(frame_id)
            snapshot = self.wait_snapshot(
                lambda s, i=frame_id: s.telemetry["azimuth_deg"] == float(i),
                f"result {frame_id} during blocked inference")
            self.assertEqual(snapshot.telemetry["localization_sequence_id"], frame_id)
        self.assertEqual(len(segmenter.calls), 1)
        self.assertFalse(segmenter.release.is_set())

    def test_acoustic_results_continue_while_composition_is_blocked(self):
        audio = FakeAudio()
        runner = make_runner(audio=audio)
        entered, release = threading.Event(), threading.Event()
        original = runner.render_overlay

        def blocked_overlay(*args):
            entered.set()
            release.wait()
            return original(*args)

        runner.render_overlay = blocked_overlay
        camera = FakeCamera()
        camera.show(1)
        controller = self.launch(runner, FakeSupervisor(camera))
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(WAIT))
        version = 0
        for frame_id in range(1, 6):
            audio.push(frame_id)
            deadline = time.monotonic() + WAIT
            state = None
            while state is None or state.outcome is None or state.outcome.sequence_id != frame_id:
                self.assertLess(time.monotonic(), deadline)
                version, state = controller.acoustics.wait_newer(version, 0.5)
        self.assertFalse(release.is_set())
        release.set()

    def test_timeout_publication_does_not_hide_an_unread_result(self):
        controller = make_controller(make_runner())
        worker = controller.acoustic_worker
        audio = controller.runner.audio
        audio.push(1)
        worker.iterate()
        worker.iterate()  # times out
        _, state = controller.acoustics.get()
        self.assertEqual(state.iteration_telemetry["localization_status"], "no_audio_frame")
        self.assertEqual(state.outcome.sequence_id, 1)
        self.assertTrue(state.outcome.has_direction)

    def test_noise_gate_and_music_failure_are_newer_outcomes(self):
        def localize(frame):
            if frame.frame_id == 2:
                return AcousticResult(valid_metadata(
                    frame, valid=False, music_status="noise_gated",
                    azimuth_deg=None, elevation_deg=None))
            if frame.frame_id == 4:
                raise ArithmeticError("synthetic")
            return AcousticResult(valid_metadata(frame))

        controller = make_controller(make_runner(localize))
        statuses = []
        for frame_id in (1, 2, 3, 4):
            controller.runner.audio.push(frame_id)
            controller.acoustic_worker.iterate()
            outcome = controller.acoustics.get()[1].outcome
            statuses.append((outcome.sequence_id, outcome.telemetry["localization_status"],
                             outcome.has_direction))
        self.assertEqual(statuses, [
            (1, "valid", True), (2, "invalid_noise_floor", False),
            (3, "valid", True), (4, "processing_error", False),
        ])

    def test_history_is_bounded(self):
        controller = make_controller(make_runner())
        for frame_id in range(1, 41):
            controller.runner.audio.push(frame_id)
            controller.acoustic_worker.iterate()
        history = controller.acoustics.get()[1].history
        self.assertEqual(len(history), pipeline.ACOUSTIC_HISTORY_SIZE)
        self.assertEqual(history[-1].sequence_id, 40)

    def test_acoustic_trace_row_is_kept_and_has_no_camera_zeros(self):
        recorder = Recorder()
        controller = make_controller(make_runner(), recorder=recorder)
        controller.runner.audio.push(1)
        controller.acoustic_worker.iterate()
        row = recorder.of("runner_iteration")[0]
        self.assertEqual(row["localization_sequence_id"], 1)
        self.assertIn("audio_read_duration_ms", row)
        self.assertIn("music_processing_duration_ms", row)
        self.assertNotIn("camera_frame_id", row)
        self.assertNotIn("yolo_inference_duration_ms", row)


class CameraAndVisionTests(PipelineCase):
    def vision_setup(self, segmenter=None):
        camera = FakeCamera()
        supervisor = FakeSupervisor(camera)
        recorder = Recorder()
        runner = make_runner(segmenter=segmenter)
        controller = make_controller(runner, supervisor, recorder)
        return controller, camera, supervisor, recorder

    def test_each_camera_frame_is_analysed_once(self):
        controller, camera, _, _ = self.vision_setup()
        calls = controller.runner.segmenter.calls
        for frame_id in (1, 1, 2, 2, 2, 5):
            camera.show(frame_id)
            controller.camera_feed.iterate()
            controller.vision_worker.iterate()
        self.assertEqual([value for value, _ in calls], [1, 2, 5])
        self.assertEqual({masks for _, masks in calls}, {False})

    def test_feed_publishes_a_repeated_packet_only_once(self):
        controller, camera, _, _ = self.vision_setup()
        camera.show(1)
        controller.camera_feed.iterate()
        version = controller.frames.get()[0]
        controller.camera_feed.iterate()
        self.assertEqual(controller.frames.get()[0], version)

    def test_republished_frame_is_not_analysed_again(self):
        controller, camera, _, _ = self.vision_setup()
        camera.show(1)
        controller.camera_feed.iterate()
        controller.vision_worker.iterate()
        controller.frames.publish(controller.frames.get()[1])  # new version, same frame
        controller.vision_worker.iterate()
        self.assertEqual(len(controller.runner.segmenter.calls), 1)

    def test_no_inference_without_a_real_camera_frame(self):
        controller, camera, supervisor, _ = self.vision_setup()
        supervisor.commit(None)
        controller.camera_feed.iterate()
        controller.vision_worker.iterate()
        self.assertEqual(controller.runner.segmenter.calls, [])
        snapshot = controller.composer.compose(controller.frames.get()[1], None, None)
        self.assertIsNone(snapshot.frame)

    def test_simulation_without_an_image_never_reaches_yolo(self):
        runner = make_runner()
        runner.simulate, runner.sim_image_available = True, False
        controller = pipeline.PipelineController(
            runner, limits=make_controller().limits, simulate=True)
        controller.camera_feed.iterate()
        controller.vision_worker.iterate()
        self.assertEqual(runner.segmenter.calls, [])

    def test_both_consumers_receive_the_same_frame(self):
        controller, camera, _, _ = self.vision_setup()
        camera.show(3)
        controller.camera_feed.iterate()
        controller.vision_worker.iterate()
        frame = controller.frames.get()[1]
        vision = controller.vision.get()[1]
        self.assertEqual(vision.key, frame.key)
        self.assertIs(vision.frame, frame.frame)

    def test_result_is_discarded_when_the_camera_switches_during_inference(self):
        segmenter = FakeSegmenter(block=True)
        controller, camera, supervisor, recorder = self.vision_setup(segmenter)
        camera.show(1)
        controller.camera_feed.iterate()
        thread = threading.Thread(target=controller.vision_worker.iterate)
        thread.start()
        self.assertTrue(segmenter.entered.wait(WAIT))
        replacement = FakeCamera("other", generation=2)
        supervisor.commit(replacement)
        segmenter.release.set()
        thread.join(WAIT)
        self.assertEqual(controller.vision.get(), (0, None))
        row = recorder.of("vision_inference")[0]
        self.assertFalse(row["published"])
        self.assertEqual(row["discard_reason"], "camera_generation_changed")

    def test_result_is_discarded_when_yolo_is_switched_off_during_inference(self):
        segmenter = FakeSegmenter(block=True)
        controller, camera, _, recorder = self.vision_setup(segmenter)
        camera.show(1)
        controller.camera_feed.iterate()
        thread = threading.Thread(target=controller.vision_worker.iterate)
        thread.start()
        self.assertTrue(segmenter.entered.wait(WAIT))
        controller.runner.toggle_yolo()
        segmenter.release.set()
        thread.join(WAIT)
        self.assertIsNone(controller.vision.get()[1])
        self.assertEqual(recorder.of("vision_inference")[0]["discard_reason"], "yolo_disabled")

    def test_switch_between_composition_and_publication_drops_the_frame(self):
        controller, camera, supervisor, recorder = self.vision_setup()
        controller.runner.audio.push(6)
        controller.acoustic_worker.iterate()
        camera.show(1)
        controller.camera_feed.iterate()
        controller.vision_worker.iterate()
        update = controller.frames.get()[1]
        draft = controller.composer.compose(
            update, controller.acoustics.get()[1], controller.vision.get()[1])
        self.assertIsNotNone(draft.overlay)
        supervisor.commit(FakeCamera("other", generation=2))  # the race window
        controller.publish_snapshot(draft, update)
        snapshot = controller.latest_snapshot()
        self.assertIsNone(snapshot.frame)
        self.assertIsNone(snapshot.overlay)
        self.assertIsNone(snapshot.vision)
        self.assertFalse(snapshot.telemetry["camera_connected"])
        self.assertIsNone(snapshot.telemetry["sync_delta_ms"])
        self.assertIsNone(snapshot.telemetry["yolo_box"])
        self.assertEqual(snapshot.telemetry["azimuth_deg"], 6.0)
        self.assertIsNotNone(snapshot.heatmap)
        self.assertEqual(recorder.of("snapshot_skipped")[0]["reason"], "camera_generation_changed")

    def test_generation_is_checked_while_the_snapshot_slot_is_locked(self):
        controller, camera, supervisor, _ = self.vision_setup()
        camera.show(1)
        controller.camera_feed.iterate()
        update = controller.frames.get()[1]
        draft = controller.composer.compose(update, None, None)
        locked = []
        original = supervisor.is_current
        condition = controller.snapshots._condition

        def spy(*args):
            locked.append(condition._lock.locked())
            return original(*args)

        supervisor.is_current = spy
        controller.publish_snapshot(draft, update)
        self.assertEqual(locked, [True])

    def test_old_generation_frame_is_never_published_by_the_feed(self):
        controller, camera, supervisor, _ = self.vision_setup()
        camera.show(1)
        original = camera.read

        def read_then_switch():
            packet = original()
            supervisor.commit(FakeCamera("other", generation=2))
            return packet

        camera.read = read_then_switch
        controller.camera_feed.iterate()
        self.assertEqual(controller.frames.get(), (0, None))

    def test_camera_failure_is_reported_once_and_acoustics_continue(self):
        audio = FakeAudio()
        camera = FakeCamera()
        camera.show(1)
        supervisor = FakeSupervisor(camera)
        self.launch(make_runner(audio=audio), supervisor)
        self.wait_snapshot(lambda s: s.frame is not None, "first frame")
        camera.error = RuntimeError("Camera stopped returning decoded frames.")
        self.wait_snapshot(
            lambda s: s.frame is None and s.telemetry.get("camera_read_error_type"), "failure")
        audio.push(1)
        snapshot = self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 1.0, "result")
        self.assertEqual(supervisor.failures, ["RuntimeError"])
        self.assertEqual(snapshot.telemetry["camera_reader_state"], "running")

    def test_gui_switch_clears_the_image_immediately_and_new_source_appears(self):
        camera = FakeCamera()
        camera.show(1)
        supervisor = FakeSupervisor(camera)
        controller = self.launch(make_runner(), supervisor)
        self.wait_snapshot(lambda s: s.frame is not None, "first frame")
        supervisor.commit(None)
        controller.publish_camera_unavailable()
        self.assertIsNone(controller.latest_snapshot().frame)
        replacement = FakeCamera("other", generation=2)
        replacement.show(1)  # same frame ID as the old source
        supervisor.commit(replacement)
        snapshot = self.wait_snapshot(lambda s: s.frame is not None, "new source")
        self.assertEqual(tuple(snapshot.view_key), ("other", 2, 1))


class FailureIsolationTests(PipelineCase):
    def test_yolo_exception_shows_live_video_and_keeps_acoustics(self):
        audio = FakeAudio()
        camera = FakeCamera()
        camera.show(1)
        segmenter = FakeSegmenter(result=RuntimeError("synthetic"))
        self.launch(make_runner(audio=audio, segmenter=segmenter), FakeSupervisor(camera))
        self.wait_snapshot(lambda s: s.telemetry.get("yolo_status") == "error", "YOLO error")
        audio.push(1)
        snapshot = self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 1.0, "result")
        self.assertIsNotNone(snapshot.frame)
        self.assertIsNone(snapshot.vision)
        self.assertEqual(self.controller.vision_worker.error_count, 0)

    def test_unexpected_acoustic_error_is_published_and_the_worker_recovers(self):
        runner = make_runner()
        original, failed = runner.acoustic_step, threading.Event()

        def fail_once():
            if not failed.is_set():
                failed.set()
                raise LookupError("synthetic")
            return original()

        runner.acoustic_step = fail_once
        self.launch(runner)
        self.wait_snapshot(
            lambda s: s.telemetry.get("localization_error_type") == "LookupError", "failure")
        runner.audio.push(3)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 3.0, "recovery")
        self.assertEqual(self.recorder.of("pipeline_error")[0]["worker"], "AcousticWorker")

    def test_composer_error_removes_the_old_peak_and_does_not_stop_acoustics(self):
        runner = make_runner()
        controller = self.launch(runner)
        runner.audio.push(1)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 1.0, "first result")
        original = controller.composer.compose

        def broken(*_args):
            raise KeyError("synthetic")

        controller.composer.compose = broken
        snapshot = self.wait_snapshot(
            lambda s: s.telemetry.get("composer_error_type") == "KeyError", "composer error")
        self.assertIsNone(snapshot.telemetry["azimuth_deg"])
        runner.audio.push(2)
        self.assertTrue(wait_until(
            lambda: controller.acoustics.get()[1].outcome.sequence_id == 2))
        controller.composer.compose = original
        runner.audio.push(3)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 3.0, "recovery")

    def test_recorder_and_session_log_failures_are_isolated(self):
        runner = make_runner()
        runner.logger.record_frame.side_effect = OSError("disk full")
        controller = self.launch(runner)

        def broken(*_args):
            raise OSError("disk full")

        self.recorder.record_event = broken
        runner.audio.push(1)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 1.0, "result")
        self.assertEqual(controller.acoustic_worker.error_count, 0)
        self.assertEqual(controller.composer_worker.error_count, 0)

    def test_expired_result_is_removed_without_any_new_input(self):
        runner = make_runner()
        self.launch(runner, acoustic_max_age_ms=60.0)
        runner.audio.push(1)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 1.0, "result")
        snapshot = self.wait_snapshot(
            lambda s: s.telemetry["acoustic_result_state"] == "expired", "expiry")
        self.assertIsNone(snapshot.telemetry["azimuth_deg"])

    def test_audio_recovery_does_not_stop_the_display(self):
        runner = make_runner()
        audio = runner.audio
        camera = FakeCamera()
        camera.show(1)
        restarting, release = threading.Event(), threading.Event()
        original_start = audio.start

        def slow_start():
            restarting.set()
            release.wait()
            original_start()

        audio.start = slow_start
        runner._clock = lambda: 1e9 if restart_due.is_set() else 0.0
        restart_due = threading.Event()
        self.addCleanup(release.set)
        self.launch(runner, FakeSupervisor(camera))
        audio.fail(RuntimeError("synthetic callback failure"))
        self.wait_snapshot(
            lambda s: s.telemetry["localization_status"] in ("audio_read_error", "audio_unavailable"),
            "audio failure")
        restart_due.set()
        self.assertTrue(restarting.wait(WAIT))
        camera.show(2)  # arrives while the restart is blocked
        self.wait_snapshot(lambda s: s.view_key is not None and s.view_key.frame_id == 2, "frame 2")
        release.set()
        audio.push(7)
        self.wait_snapshot(lambda s: s.telemetry["azimuth_deg"] == 7.0, "recovered result")


class ShutdownTests(PipelineCase):
    def assert_audio_closed_once(self, audio):
        self.assertEqual(audio.stop_calls, 1)
        self.assertEqual(audio.stop_threads, ["AcousticWorker"])

    def test_normal_shutdown_closes_each_device_once(self):
        runner, supervisor = make_runner(), FakeSupervisor(FakeCamera())
        controller = self.launch(runner, supervisor)
        self.assertTrue(runner.audio.read_started.wait(WAIT))
        self.assertEqual(controller.shutdown(), [])
        self.assertEqual(controller.shutdown(), [])  # repeated call is harmless
        runner.close()
        self.assert_audio_closed_once(runner.audio)
        self.assertEqual((supervisor.start_calls, supervisor.shutdown_calls), (1, 1))

    def test_hung_inference_does_not_delay_audio_or_camera_shutdown(self):
        segmenter = FakeSegmenter(block=True)
        runner, camera = make_runner(segmenter=segmenter), FakeCamera()
        camera.show(1)
        supervisor = FakeSupervisor(camera)
        controller = self.launch(runner, supervisor)
        self.assertTrue(segmenter.entered.wait(WAIT))
        failures = controller.shutdown(vision_timeout=0.05)
        self.assertEqual(len(failures), 1)
        self.assertIn("vision worker", failures[0])
        self.assert_audio_closed_once(runner.audio)
        self.assertEqual(supervisor.shutdown_calls, 1)
        # A late result is not published after the stop.
        segmenter.release.set()
        self.assertTrue(controller.vision_worker.join(WAIT))
        self.assertIsNone(controller.vision.get()[1])

    def test_shutdown_while_inference_finishes_in_time(self):
        segmenter = FakeSegmenter(block=True)
        runner, camera = make_runner(segmenter=segmenter), FakeCamera()
        camera.show(1)
        controller = self.launch(runner, FakeSupervisor(camera))
        self.assertTrue(segmenter.entered.wait(WAIT))
        controller.request_stop()
        segmenter.release.set()
        self.assertEqual(controller.shutdown(), [])

    def test_shutdown_during_audio_recovery_closes_after_the_restart(self):
        runner = make_runner()
        audio = runner.audio
        runner._clock = lambda: next(ticks)
        ticks = iter(range(0, 10**9, 100))
        restarting, release = threading.Event(), threading.Event()
        calls = []
        original_stop = audio.stop

        def start():
            restarting.set()
            release.wait()
            calls.append("start")

        def stop():
            calls.append("stop")
            original_stop()

        audio.start, audio.stop = start, stop
        controller = self.launch(runner)
        audio.fail(RuntimeError("synthetic"))
        self.assertTrue(restarting.wait(WAIT))
        controller.request_stop()
        release.set()
        self.assertEqual(controller.shutdown(), [])
        # Recovery's own stop/start pair, then exactly one final close.
        self.assertEqual(calls, ["stop", "start", "stop"])

    def test_hung_camera_shutdown_is_bounded(self):
        supervisor = FakeSupervisor()
        supervisor.shutdown_block = threading.Event()
        self.addCleanup(supervisor.shutdown_block.set)
        runner = make_runner()
        controller = self.launch(runner, supervisor)
        self.assertTrue(runner.audio.read_started.wait(WAIT))
        self.assertEqual(controller.shutdown(camera_timeout=0.05), ["camera shutdown still running"])
        self.assert_audio_closed_once(runner.audio)

    def test_shutdown_before_start_still_closes_audio(self):
        runner = make_runner()
        controller = make_controller(runner)
        self.assertEqual(controller.shutdown(), [])
        self.assertEqual(runner.audio.stop_calls, 1)

    def test_process_exits_while_inference_hangs(self):
        root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent("""
            from test.pipeline_support import *
            camera = FakeCamera(); camera.show(1)
            segmenter = FakeSegmenter(block=True)
            runner = make_runner(segmenter=segmenter)
            controller = make_controller(runner, FakeSupervisor(camera))
            controller.start()
            assert segmenter.entered.wait(WAIT)
            failures = controller.shutdown(vision_timeout=0.05)
            print("AUDIO_STOPS", runner.audio.stop_calls, "FAILURES", len(failures))
        """)
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=root, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("AUDIO_STOPS 1 FAILURES 1", result.stdout)


if __name__ == "__main__":
    unittest.main()
