"""C-02: pairing, freshness and generation rules of the snapshot composer.

Pure function tests with a synthetic clock: no threads, devices or YOLO.
"""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np

from .pipeline_support import composer, detection, make_runner, pipeline_types

FrameKey = pipeline_types.FrameKey
T0 = 1000.0


class ComposerTests(unittest.TestCase):
    def setUp(self):
        self.now = T0
        self.current_generation = 1
        self.runner = make_runner()
        self.runner.render_overlay = Mock(side_effect=lambda tel, img, det, heat: img.copy())
        self.runner.visualizer.angle_to_image = lambda az, el, w, h: (int(az), 4)
        self.composer = composer.SnapshotComposer(
            self.runner,
            camera_is_current=lambda update: update.generation == self.current_generation,
            lifecycle=lambda: {"camera_lifecycle_state": "online"},
            sync_tolerance_ms=100.0, acoustic_max_age_ms=256.0, vision_max_age_sec=2.0,
            clock=lambda: self.now,
        )

    # --- builders ------------------------------------------------------
    def outcome(self, sequence_id, audio_at, status="valid", completed_at=None):
        telemetry = self.runner._init_empty_telemetry(include_sync_stats=False)
        completed_at = audio_at + 0.02 if completed_at is None else completed_at
        valid = status == "valid"
        telemetry.update(
            localization_sequence_id=sequence_id, localization_status=status,
            audio_frame_id=sequence_id, audio_timestamp=audio_at,
            result_timestamp=completed_at, audio_connected=True,
            azimuth_deg=float(sequence_id) if valid else None,
            elevation_deg=1.0 if valid else None,
            peak_valid=valid, peak_direction_available=valid,
        )
        return pipeline_types.AcousticOutcome(
            telemetry=telemetry, heatmap=np.full((2, 2), float(sequence_id)) if valid else None,
            sequence_id=sequence_id, audio_timestamp=audio_at, completed_at=completed_at,
        )

    def state(self, *outcomes, iteration=None):
        return pipeline_types.AcousticState(
            iteration_telemetry=iteration or outcomes[-1].telemetry,
            outcome=outcomes[-1], history=tuple(outcomes),
        )

    def timeout_iteration(self):
        telemetry = self.runner._init_empty_telemetry(include_sync_stats=False)
        telemetry.update(localization_status="no_audio_frame", audio_connected=True,
                         audio_read_outcome="timeout_no_new_eligible_frame", runner_iteration_id=99)
        return telemetry

    def camera(self, frame_id, at, generation=1, source="test", recent=None):
        key = FrameKey(source, generation, frame_id)
        return pipeline_types.CameraUpdate(
            key=key, frame=np.full((24, 32, 3), frame_id, np.uint8), timestamp=at,
            generation=generation, recent=recent or ((key, at),),
        )

    def vision(self, frame_id, at, generation=1, source="test", **extra):
        values = dict(
            key=FrameKey(source, generation, frame_id),
            frame=np.full((24, 32, 3), frame_id, np.uint8), camera_timestamp=at,
            inference_id=7, started_at=at + 0.01, completed_at=at + 0.11,
            detections=(detection(),), generation=generation,
        )
        values.update(extra)
        return pipeline_types.VisionUpdate(**values)

    def drawn(self):
        """(frame value, detections, heatmap) passed to the last overlay call."""
        _, image, detections, heatmap = self.runner.render_overlay.call_args.args
        return int(image[0, 0, 0]), detections, heatmap

    # --- detections ----------------------------------------------------
    def test_detections_are_drawn_only_on_the_frame_they_came_from(self):
        snapshot = self.composer.compose(
            self.camera(9, T0 - 0.01), self.state(self.outcome(1, T0 - 0.05)),
            self.vision(5, T0 - 0.15),
        )
        frame_value, detections, _ = self.drawn()
        self.assertEqual(frame_value, 5)  # the analysed frame, not live frame 9
        self.assertEqual(len(detections), 1)
        self.assertEqual(snapshot.view_key.frame_id, 5)
        self.assertEqual(int(snapshot.frame[0, 0, 0]), 5)
        self.assertEqual(snapshot.view_telemetry["camera_frame_id"], 5)
        self.assertEqual(snapshot.view_telemetry["view_mode"], "analysed")
        self.assertEqual(snapshot.telemetry["camera_frame_id"], 9)
        self.assertEqual(snapshot.telemetry["view_camera_frame_id"], 5)

    def test_live_video_without_detections_when_vision_cannot_be_shown(self):
        live = self.camera(9, T0 - 0.01)
        cases = {
            "waiting": None,
            "error": self.vision(5, T0 - 0.15, error_type="RuntimeError", detections=()),
            "stale": self.vision(5, T0 - 2.1),
        }
        for status, vision in cases.items():
            with self.subTest(status=status):
                snapshot = self.composer.compose(live, None, vision)
                self.assertEqual(self.drawn()[:2], (9, ()))
                self.assertEqual(snapshot.telemetry["yolo_status"], status)
                self.assertIsNone(snapshot.telemetry["yolo_box"])
                self.assertEqual(snapshot.view_key, live.key)
                self.assertIsNone(snapshot.vision)

    def test_disabled_or_unavailable_yolo_shows_live_video(self):
        live, vision = self.camera(9, T0 - 0.01), self.vision(5, T0 - 0.1)
        self.runner.yolo_enabled = False
        snapshot = self.composer.compose(live, None, vision)
        self.assertEqual(self.drawn()[:2], (9, ()))
        self.assertEqual(snapshot.telemetry["yolo_object"], "DISABLED")
        self.runner.yolo_enabled = True
        self.runner.segmenter = None
        snapshot = self.composer.compose(live, None, vision)
        self.assertEqual(self.drawn()[:2], (9, ()))
        self.assertEqual(snapshot.telemetry["yolo_status"], "unavailable")

    def test_repeated_frame_id_from_an_older_generation_or_source_is_not_matched(self):
        self.current_generation = 2
        live = self.camera(5, T0 - 0.01, generation=2)
        for vision in (
            self.vision(5, T0 - 0.1, generation=1),
            self.vision(5, T0 - 0.1, generation=2, source="other"),
        ):
            with self.subTest(key=vision.key):
                snapshot = self.composer.compose(live, None, vision)
                self.assertEqual(self.drawn()[1], ())
                self.assertEqual(snapshot.telemetry["yolo_status"], "waiting")

    def test_generations_are_compared_even_if_both_pass_the_currency_check(self):
        # A switch can land between the check of the frame and of the detections.
        self.composer.camera_is_current = lambda _update: True
        snapshot = self.composer.compose(
            self.camera(5, T0 - 0.01, generation=1), None,
            self.vision(5, T0 - 0.1, generation=2))
        self.assertEqual(self.drawn()[1], ())
        self.assertEqual(snapshot.telemetry["yolo_status"], "waiting")

    def test_outdated_camera_generation_is_not_shown(self):
        self.current_generation = 2
        snapshot = self.composer.compose(
            self.camera(5, T0 - 0.01, generation=1), self.state(self.outcome(1, T0 - 0.05)),
            self.vision(5, T0 - 0.1, generation=1),
        )
        self.runner.render_overlay.assert_not_called()
        self.assertIsNone(snapshot.frame)
        self.assertFalse(snapshot.telemetry["camera_connected"])
        self.assertEqual(snapshot.telemetry["azimuth_deg"], 1.0)  # acoustics unaffected

    # --- acoustic freshness ---------------------------------------------
    def test_result_survives_a_single_read_timeout(self):
        result = self.outcome(4, T0 - 0.12)
        snapshot = self.composer.compose(
            None, self.state(result, iteration=self.timeout_iteration()), None)
        telemetry = snapshot.telemetry
        self.assertEqual(telemetry["azimuth_deg"], 4.0)
        self.assertTrue(telemetry["peak_direction_available"])
        self.assertEqual(telemetry["acoustic_result_state"], "fresh")
        self.assertAlmostEqual(telemetry["acoustic_result_age_ms"], 100.0, places=3)
        self.assertEqual(telemetry["acoustic_result_max_age_ms"], 256.0)
        # Stream state still comes from the newest iteration.
        self.assertEqual(telemetry["audio_read_outcome"], "timeout_no_new_eligible_frame")
        self.assertEqual(telemetry["runner_iteration_id"], 99)
        self.assertIsNotNone(snapshot.heatmap)

    def test_result_expires_after_the_configured_limit(self):
        state = self.state(self.outcome(4, T0, completed_at=T0))
        self.now = T0 + 0.2559
        self.assertEqual(self.composer.compose(None, state, None).telemetry["azimuth_deg"], 4.0)
        self.now = T0 + 0.2561
        snapshot = self.composer.compose(None, state, None)
        telemetry = snapshot.telemetry
        self.assertEqual(telemetry["acoustic_result_state"], "expired")
        self.assertEqual(telemetry["direction_unavailable_reason"], "result_expired")
        self.assertIsNone(telemetry["azimuth_deg"])
        self.assertIsNone(telemetry["localization_sequence_id"])
        self.assertFalse(telemetry["peak_direction_available"])
        self.assertEqual(telemetry["acoustic_result_latest_sequence_id"], 4)
        self.assertIsNone(snapshot.heatmap)

    def test_newer_gated_or_failed_outcome_replaces_an_older_valid_peak(self):
        for status in ("invalid_noise_floor", "processing_error"):
            with self.subTest(status=status):
                older = self.outcome(1, T0 - 0.10)
                newer = self.outcome(2, T0 - 0.05, status=status)
                # The displayed frame is closest in time to the OLD valid peak.
                snapshot = self.composer.compose(
                    self.camera(9, T0 - 0.01), self.state(older, newer),
                    self.vision(5, T0 - 0.10))
                self.assertEqual(snapshot.telemetry["localization_status"], status)
                self.assertFalse(snapshot.view_telemetry["peak_direction_available"])
                self.assertIsNone(snapshot.view_telemetry["azimuth_deg"])
                self.assertIsNone(self.drawn()[2])

    def test_no_outcome_yet_is_reported_explicitly(self):
        telemetry = self.composer.compose(None, None, None).telemetry
        self.assertEqual(telemetry["acoustic_result_state"], "none")
        self.assertIsNone(telemetry["acoustic_result_age_ms"])

    # --- pairing and sync -------------------------------------------------
    def test_view_uses_the_result_closest_to_the_displayed_frame(self):
        results = [self.outcome(i, T0 - 0.2 + 0.04 * i) for i in range(1, 5)]
        snapshot = self.composer.compose(
            self.camera(9, T0 - 0.01), self.state(*results), self.vision(5, T0 - 0.115))
        self.assertEqual(snapshot.telemetry["localization_sequence_id"], 4)
        self.assertEqual(snapshot.telemetry["azimuth_deg"], 4.0)
        view = snapshot.view_telemetry
        self.assertEqual(view["localization_sequence_id"], 2)
        self.assertEqual(view["azimuth_deg"], 2.0)
        self.assertEqual(view["view_result_sequence_id"], 2)
        self.assertAlmostEqual(view["sync_delta_ms"], 5.0, places=3)
        self.assertEqual(float(self.drawn()[2][0, 0]), 2.0)  # heatmap of the same result
        self.assertEqual(view["overlay_u"], 2)
        self.assertEqual(snapshot.telemetry["overlay_u"], 4)

    def test_sync_is_measured_once_per_result_against_the_frame_at_music_end(self):
        result = self.outcome(1, T0 - 0.10, completed_at=T0 - 0.08)
        recent = tuple(
            (FrameKey("test", 1, i), T0 - 0.13 + 0.03 * i) for i in range(1, 5))
        # Frames at -100, -70, -40, -10 ms; MUSIC ended at -80 ms.
        live = self.camera(4, T0 - 0.01, recent=recent)
        first = self.composer.compose(live, self.state(result), None).telemetry
        self.assertAlmostEqual(first["sync_delta_ms"], 0.0, places=3)
        self.assertTrue(first["synchronized"])
        second = self.composer.compose(self.camera(5, T0), self.state(result), None).telemetry
        self.assertAlmostEqual(second["sync_delta_ms"], 0.0, places=3)
        self.runner.diagnostics.record_sync_delta.assert_called_once()

    def test_ground_truth_error_uses_the_newest_result(self):
        self.runner.gt_click = (10, 4)
        snapshot = self.composer.compose(
            self.camera(9, T0 - 0.01), self.state(self.outcome(4, T0 - 0.05)), None)
        self.assertEqual(snapshot.telemetry["pixel_error_gt"], 6.0)

    def test_overlay_failure_keeps_the_result_and_the_raw_frame(self):
        self.runner.render_overlay = Mock(side_effect=ValueError("synthetic"))
        snapshot = self.composer.compose(
            self.camera(9, T0 - 0.01), self.state(self.outcome(4, T0 - 0.05)), None)
        self.assertEqual(snapshot.telemetry["overlay_error_type"], "ValueError")
        self.assertEqual(snapshot.telemetry["azimuth_deg"], 4.0)
        np.testing.assert_array_equal(snapshot.overlay, snapshot.frame)

    # --- immutability -----------------------------------------------------
    def test_snapshot_cannot_be_modified(self):
        snapshot = self.composer.compose(
            self.camera(9, T0 - 0.01), self.state(self.outcome(4, T0 - 0.05)), None)
        with self.assertRaises(AttributeError):
            snapshot.frame = None
        for mapping in (snapshot.telemetry, snapshot.view_telemetry):
            with self.assertRaises(TypeError):
                mapping["azimuth_deg"] = 0.0
        for array in (snapshot.frame, snapshot.overlay, snapshot.heatmap):
            with self.assertRaises(ValueError):
                array[0, 0] = 0

    def test_real_overlay_code_draws_boxes_and_marker_on_a_read_only_frame(self):
        runner = make_runner()
        self.composer.runner = runner
        frame = np.zeros((48, 64, 3), np.uint8)
        frame.flags.writeable = False
        telemetry = {"peak_direction_available": True, "azimuth_deg": 1.0, "elevation_deg": 1.0}
        runner.annotate_projection(telemetry, 64, 48, (20, 20))
        overlay = runner.render_overlay(telemetry, frame, (detection(),), np.ones((2, 2)))
        self.assertGreater(int(overlay.max()), 0)
        self.assertEqual(int(frame.max()), 0)
        self.assertTrue(telemetry["heatmap_overlay_rendered"])


if __name__ == "__main__":
    unittest.main()
