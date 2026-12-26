"""
demo.core.experiment_manager
============================
Orchestrates validation trials for Mode 4 (Horizontal) and Mode 5 (Vertical),
computes empirical statistics, assigns persistent Run IDs, saves specific trial artifacts,
and records experiments to SQLite.

Persistence states of a finished trial (C-24):

    collected                  frames complete, held in memory only
    queued                     accepted by the background saver
    saved                      database transaction committed, all files written
    saved_with_missing_files   transaction committed, some files not written
    failed                     not in the database

A run ID is reserved atomically (demo.data.run_journal) and never reused.
Files are written to a staging folder and published with one rename, so a run
folder is never overwritten and never half-written.
"""

from __future__ import annotations
import io
import json
import os
import queue
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple
import numpy as np

from demo.data import run_journal
from demo.data.models import ExperimentRecord, ArtifactRecord
from demo.data.repository import ExperimentRepository
from demo.data.run_journal import RunJournal, run_prefix
from demo.core.logger import to_json_serializable, write_jpeg, NumpyJSONEncoder
from demo.recording.atomic_files import rename_with_retry, write_bytes, write_json

STATE_COLLECTED = "collected"
STATE_QUEUED = "queued"
STATE_SAVED = "saved"
STATE_SAVED_WITH_MISSING_FILES = "saved_with_missing_files"
STATE_FAILED = "failed"
_FINAL_STATES = (STATE_SAVED, STATE_SAVED_WITH_MISSING_FILES, STATE_FAILED)
_MAX_RECEIPTS = 64


@dataclass(frozen=True)
class SaveReceipt:
    """Persistence state of one finished trial."""

    run_id: str
    state: str
    detail: str = ""
    missing_files: Tuple[str, ...] = ()

    @property
    def final(self) -> bool:
        return self.state in _FINAL_STATES

    def describe(self) -> str:
        if self.state == STATE_SAVED:
            return "Saved to database"
        if self.state == STATE_SAVED_WITH_MISSING_FILES:
            return f"Saved; missing files: {', '.join(self.missing_files)}"
        if self.state == STATE_FAILED:
            return f"NOT SAVED ({self.detail})" if self.detail else "NOT SAVED"
        return "Saving..."


class ExperimentManager:
    """Coordinates validation trials, artifact persistence, and SQLite integration."""

    def __init__(
        self,
        repository: ExperimentRepository,
        session_id: str,
        data_dir: Optional[str] = None,
        base_runs_dir: Optional[str] = None,
    ) -> None:
        self.repo = repository
        self.session_id = session_id
        self.project_root = self.repo.project_root

        if base_runs_dir is not None:
            self.runs_dir = os.path.abspath(base_runs_dir)
            self.data_dir = os.path.dirname(self.runs_dir)
        elif data_dir is not None:
            self.data_dir = os.path.abspath(data_dir)
            self.runs_dir = os.path.join(self.data_dir, "runs")
        else:
            self.data_dir = os.path.join(self.project_root, "data")
            self.runs_dir = os.path.join(self.data_dir, "runs")

        os.makedirs(self.runs_dir, exist_ok=True)
        self.journal = RunJournal(self.runs_dir)
        # Highest run numbers already in the database, read once here so that
        # finishing a trial on the GUI thread never waits for SQLite.
        self._database_highest = {
            prefix: int(self.repo.get_next_run_id(test_type).split("-")[1]) - 1
            for prefix, test_type in (("H", "horizontal"), ("V", "vertical"))
        }
        self._receipt_lock = threading.Lock()
        self._receipts: "OrderedDict[str, SaveReceipt]" = OrderedDict()
        self._finished_receipts: Deque[SaveReceipt] = deque(maxlen=_MAX_RECEIPTS)

        # Thread-safe bounded save queue and background worker
        self._save_queue: queue.Queue = queue.Queue(maxsize=16)
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="ExperimentArtifactWorker",
            daemon=True,
        )

        # Register working session in database
        self.repo.register_session(self.session_id, notes="GUI Demo Session")

        # Active trial state
        self.trial_active = False
        self.test_type = ""  # 'horizontal' or 'vertical'
        self.target_label = ""  # e.g. 'LEFT', 'CENTER', 'RIGHT', 'ABOVE', 'LEVEL', 'BELOW'
        self.target_frames = 20
        self.gt_click: Optional[Tuple[int, int]] = None
        self.start_timestamp = ""

        # In-progress frame accumulation
        self.collected_frames: List[Dict[str, Any]] = []
        self._last_counted_sequence_id: Optional[Any] = None
        self._projections: List[Dict[str, Any]] = []
        self.latest_raw_image: Optional[np.ndarray] = None
        self.latest_overlaid_image: Optional[np.ndarray] = None
        self.latest_telemetry: Optional[Dict[str, Any]] = None
        self.latest_heatmap: Optional[np.ndarray] = None

        # Most recent trial whose database commit is confirmed
        self.last_saved_experiment: Optional[ExperimentRecord] = None
        self.last_error: Optional[str] = None
        self._worker_thread.start()

    # ------------------------------------------------------------------
    # Persistence state
    # ------------------------------------------------------------------

    def _set_receipt(self, receipt: SaveReceipt) -> None:
        with self._receipt_lock:
            self._receipts[receipt.run_id] = receipt
            self._receipts.move_to_end(receipt.run_id)
            while len(self._receipts) > _MAX_RECEIPTS:
                self._receipts.popitem(last=False)
            if receipt.final:
                self._finished_receipts.append(receipt)

    def save_receipt(self, run_id: Optional[str]) -> Optional[SaveReceipt]:
        """State of a trial finished in this session, else None."""
        with self._receipt_lock:
            return self._receipts.get(run_id)

    def poll_save_results(self) -> List[SaveReceipt]:
        """Final states reached since the last call."""
        with self._receipt_lock:
            results = list(self._finished_receipts)
            self._finished_receipts.clear()
        return results

    def _fail(self, run_id: str, detail: str) -> None:
        self.last_error = detail
        self._set_receipt(SaveReceipt(run_id, STATE_FAILED, detail))
        print(f"[ExperimentManager] ERROR: trial {run_id} NOT SAVED: {detail}")

    def is_running(self) -> bool:
        """Check whether a validation trial is actively collecting frames."""
        return self.trial_active

    def get_progress(self) -> Tuple[int, int, float]:
        """Return (collected_count, target_count, fraction_0_to_1)."""
        collected = len(self.collected_frames)
        target = max(1, self.target_frames)
        prog = min(1.0, collected / float(target))
        return collected, target, prog

    def start_trial(
        self,
        test_type: str,
        target_label: str,
        target_frames: int = 20,
        gt_click: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Start a new validation trial.
        Note: Clicking ground truth alone does NOT start a trial.
        A trial is only started when explicitly requested by user action.
        """
        self.trial_active = True
        self.test_type = test_type.lower()
        self.target_label = target_label.upper()
        self.target_frames = max(1, target_frames)
        self.gt_click = gt_click
        self.start_timestamp = datetime.now().isoformat()

        self.collected_frames = []
        self.latest_raw_image = None
        self.latest_overlaid_image = None
        self.latest_telemetry = None
        self.latest_heatmap = None
        self.last_error = None
        self._last_counted_sequence_id = None
        self._projections = []

        print(f"[ExperimentManager] Started {self.test_type} trial for [{self.target_label}] (Target: {self.target_frames} frames, GT: {self.gt_click})")

    def cancel_trial(self) -> None:
        """
        Cancel the active trial if interrupted.
        Discards collected frames without creating a database entry.
        """
        if self.trial_active:
            print(f"[ExperimentManager] Interrupted/Cancelled {self.test_type} trial [{self.target_label}]. No database record created.")
        self.trial_active = False
        self.collected_frames = []

    def add_frame(
        self,
        telemetry: Dict[str, Any],
        raw_image: Optional[np.ndarray] = None,
        overlaid_image: Optional[np.ndarray] = None,
        heatmap: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[ExperimentRecord]]:
        """
        Accumulate a valid pipeline frame into the active trial.
        Returns:
            (is_finished, experiment_record_if_just_finished)
        """
        if not self.trial_active:
            return False, None

        # Store latest visual assets as candidates for trial artifacts
        if raw_image is not None and raw_image.size > 0:
            self.latest_raw_image = raw_image.copy()
        if overlaid_image is not None and overlaid_image.size > 0:
            self.latest_overlaid_image = overlaid_image.copy()
        if heatmap is not None and heatmap.size > 0:
            self.latest_heatmap = heatmap.copy()
        self.latest_telemetry = telemetry.copy()

        # Count each acoustic localization at most once. Camera-state
        # republications copy the previous telemetry (including its
        # localization_sequence_id); they are not new observations.
        sequence_id = telemetry.get("localization_sequence_id")
        is_new_localization = (
            sequence_id is not None and sequence_id != self._last_counted_sequence_id
        )

        # Check if frame is acoustic-valid
        if is_new_localization and telemetry.get(
            "peak_direction_available", telemetry.get("peak_valid", False)
        ):
            self._last_counted_sequence_id = sequence_id
            az = float(telemetry.get("azimuth_deg", 90.0))
            el = float(telemetry.get("elevation_deg", -6.0))
            # Synchronization is recorded only when it was actually measured
            # for this snapshot; otherwise it is None (never 0.0 / True).
            raw_sync_delta = telemetry.get("sync_delta_ms")
            sync_measured = (
                raw_sync_delta is not None
                and bool(telemetry.get("camera_connected", False))
                and bool(telemetry.get("audio_connected", False))
            )
            sync_delta = float(raw_sync_delta) if sync_measured else None
            sync_ok = bool(telemetry.get("synchronized", False)) if sync_measured else None
            px_err = telemetry.get("pixel_error_gt")

            frame_entry = {
                "az": az,
                "el": el,
                "sync_delta_ms": sync_delta,
                "synchronized": sync_ok,
                "pixel_error": float(px_err) if px_err is not None else None,
            }
            self.collected_frames.append(frame_entry)
            # Camera source and FOV used for the projection (C-32); more than
            # one entry means that the source changed during the trial.
            projection = {
                "source_id": telemetry.get("camera_source_id"),
                "fov_h_deg": telemetry.get("camera_fov_h_deg"),
                "fov_v_deg": telemetry.get("camera_fov_v_deg"),
                "fov_status": telemetry.get("camera_fov_status"),
            }
            if projection not in self._projections:
                self._projections.append(projection)

        # Check for trial completion
        if len(self.collected_frames) >= self.target_frames:
            exp_rec = self._finalize_trial()
            return True, exp_rec

        return False, None

    def _determine_status(
        self,
        test_type: str,
        target_label: str,
        median_az: float,
        median_el: float,
    ) -> str:
        """
        Determine empirical outcome status based on established physical criteria.
        Returns: 'PASS', 'OBSERVED', 'FLAGGED', or 'FAILED'.
        """
        # Multipath reflection boundary check (tabletop reflection pulls elevation to bottom boundary)
        if abs(median_el - (-18.75)) < 0.25:
            return "FLAGGED"

        if test_type == "horizontal":
            if target_label == "LEFT":
                return "PASS" if median_az > 95.0 else "OBSERVED"
            elif target_label == "CENTER":
                return "PASS" if 85.0 <= median_az <= 95.0 else "OBSERVED"
            elif target_label == "RIGHT":
                return "PASS" if median_az < 85.0 else "OBSERVED"
        elif test_type == "vertical":
            if target_label == "ABOVE":
                return "PASS" if median_el > 0.0 else "OBSERVED"
            elif target_label == "LEVEL":
                return "PASS" if -12.0 <= median_el <= 0.0 else "OBSERVED"
            elif target_label == "BELOW":
                return "PASS" if median_el < -12.0 else "OBSERVED"

        return "OBSERVED"

    def _finalize_trial(self) -> Optional[ExperimentRecord]:
        """
        Compute statistics, assign persistent Run ID, save artifacts,
        and insert into SQLite database.
        """
        self.trial_active = False

        if not self.collected_frames:
            print("[ExperimentManager] Warning: Finalize called with zero collected frames.")
            return None

        az_arr = np.array([f["az"] for f in self.collected_frames])
        el_arr = np.array([f["el"] for f in self.collected_frames])
        # Sync statistics use only frames where sync was measured.
        sync_measured_frames = [
            f for f in self.collected_frames if f.get("sync_delta_ms") is not None
        ]
        sync_deltas = np.array([f["sync_delta_ms"] for f in sync_measured_frames], dtype=np.float64)
        sync_flags = np.array([bool(f["synchronized"]) for f in sync_measured_frames], dtype=bool)

        px_errs = [f["pixel_error"] for f in self.collected_frames if f["pixel_error"] is not None]
        median_px_err = float(np.median(px_errs)) if px_errs else None

        median_az = float(np.median(az_arr))
        std_az = float(np.std(az_arr))
        median_el = float(np.median(el_arr))
        std_el = float(np.std(el_arr))
        # None (stored as SQL NULL) when no frame in the trial had a measured
        # camera/audio pair; never a fabricated 100 % / 0.0 ms.
        sync_pct = float(np.mean(sync_flags) * 100.0) if sync_flags.size > 0 else None
        med_sync_ms = float(np.median(sync_deltas)) if sync_deltas.size > 0 else None
        max_sync_ms = float(np.max(sync_deltas)) if sync_deltas.size > 0 else None

        # Outcome status
        status = self._determine_status(self.test_type, self.target_label, median_az, median_el)

        # Reserve a unique, persistent Run ID
        reservation_error = None
        prefix = run_prefix(self.test_type)
        try:
            run_id = self.journal.reserve(prefix, self._database_highest[prefix])
        except Exception as exc:
            run_id = f"UNSAVED-{datetime.now().strftime('%H%M%S%f')}"
            reservation_error = f"no run ID could be reserved: {type(exc).__name__}"
        timestamp = datetime.now().isoformat()

        gt_x = self.gt_click[0] if self.gt_click else None
        gt_y = self.gt_click[1] if self.gt_click else None

        # Build experiment record
        record = ExperimentRecord(
            run_id=run_id,
            session_id=self.session_id,
            timestamp=timestamp,
            test_type=self.test_type,
            target_label=self.target_label,
            frame_count=len(self.collected_frames),
            median_azimuth=median_az,
            median_elevation=median_el,
            azimuth_std=std_az,
            elevation_std=std_el,
            ground_truth_x=gt_x,
            ground_truth_y=gt_y,
            pixel_error=median_px_err,
            sync_percentage=sync_pct,
            median_timestamp_difference_ms=med_sync_ms,
            max_timestamp_difference_ms=max_sync_ms,
            status=status,
            notes=f"{self.test_type.capitalize()} trial for {self.target_label}",
            config_metadata=json.dumps({
                "target_frames": self.target_frames,
                "start_time": self.start_timestamp,
                "sync_measured_frames": len(sync_measured_frames),
                # New trials only: acoustic results no longer wait for YOLO,
                # so their spacing differs from earlier serial trials.
                "execution_model": "independent_cadence_v1",
                "camera_projection": list(self._projections),
            }),
        )

        # ----------------------------------------------------
        # Non-blocking Persistence Task Enqueue
        # ----------------------------------------------------
        task = {
            "record": record,
            "raw_frames": list(self.collected_frames),
            "raw_image": self.latest_raw_image.copy() if self.latest_raw_image is not None else None,
            "overlaid_image": self.latest_overlaid_image.copy() if self.latest_overlaid_image is not None else None,
            "telemetry": self.latest_telemetry.copy() if self.latest_telemetry is not None else None,
            "heatmap": self.latest_heatmap.copy() if self.latest_heatmap is not None else None,
        }

        self._set_receipt(SaveReceipt(run_id, STATE_COLLECTED))
        if reservation_error is not None:
            self._fail(run_id, reservation_error)
            return record
        # Announced before the put: the saver may finish immediately after it.
        self._set_receipt(SaveReceipt(run_id, STATE_QUEUED))
        try:
            self._save_queue.put_nowait(task)
        except queue.Full:
            # The statistics stay recoverable; the images are dropped.
            self._journal(
                run_id, run_journal.FAILED, error="save queue full",
                record=to_json_serializable(record.to_dict()), artifacts=[],
            )
            self._fail(run_id, f"save queue full ({self._save_queue.maxsize} trials waiting)")
        return record

    def _journal(self, run_id: str, state: str, **fields: Any) -> None:
        """Best effort: a journal failure must not stop the save itself."""
        try:
            self.journal.write(run_id, state, **fields)
        except Exception as exc:
            print(f"[ExperimentManager] Warning: journal not updated for {run_id}: {type(exc).__name__}")

    def _report_unrecorded(self) -> None:
        """Announce trials an earlier run left without a database record."""
        try:
            missing = [
                entry["run_id"] for entry in self.journal.unrecorded()
                if self.repo.get_experiment_by_run_id(entry["run_id"]) is None
            ]
        except Exception as exc:
            print(f"[ExperimentManager] Warning: could not check unrecorded trials: {type(exc).__name__}")
            return
        if missing:
            print(
                f"[ExperimentManager] {len(missing)} earlier trial(s) are not in the database: "
                f"{', '.join(missing)}. Their data was kept; see demo/data/recover_runs.py."
            )

    def _worker_loop(self) -> None:
        """Save queued trials; after the stop event, finish what is queued."""
        self._report_unrecorded()
        while True:
            try:
                task = self._save_queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop_event.is_set():
                    return
                continue
            try:
                self._execute_save_task(task)
            except Exception as e:
                self._fail(task["record"].run_id, f"unexpected {type(e).__name__}")
            finally:
                self._save_queue.task_done()

    def _artifact_path(self, run_id: str, name: str) -> str:
        """Path stored in the database: project-relative where possible."""
        path = os.path.join(self.runs_dir, run_id, name)
        try:
            path = os.path.relpath(path, self.project_root)
        except ValueError:  # different drive
            pass
        return path.replace("\\", "/")

    @staticmethod
    def _artifact_writers(task: Dict[str, Any]) -> List[Tuple[str, str, Callable[[str], None]]]:
        """(artifact type, file name, writer) for everything this trial has."""
        record: ExperimentRecord = task["record"]
        telemetry, heatmap = task["telemetry"], task["heatmap"]

        def write_summary(path: str) -> None:
            payload = record.to_dict()
            payload["frames_collected"] = record.frame_count
            payload["raw_frames"] = task["raw_frames"]
            write_json(path, payload, cls=NumpyJSONEncoder)

        def write_heatmap(path: str) -> None:
            buffer = io.BytesIO()
            np.save(buffer, heatmap)
            write_bytes(path, buffer.getvalue())

        writers: List[Tuple[str, str, Callable[[str], None]]] = [
            ("summary", "summary.json", write_summary),
        ]
        for artifact_type, name, image in (
            ("representative_image", "representative.jpg", task["raw_image"]),
            ("overlay_image", "overlay.jpg", task["overlaid_image"]),
        ):
            if image is not None and image.size > 0:
                writers.append((
                    artifact_type, name, lambda path, image=image: write_jpeg(path, image)
                ))
        if telemetry is not None:
            writers.append(("telemetry", "telemetry.json", lambda path: write_json(
                path, to_json_serializable(telemetry), cls=NumpyJSONEncoder
            )))
        if heatmap is not None and heatmap.size > 0:
            writers.append(("heatmap", "heatmap.npy", write_heatmap))
        return writers

    def _execute_save_task(self, task: Dict[str, Any]) -> None:
        """Stage the files, publish them with one rename, then commit to SQLite."""
        record: ExperimentRecord = task["record"]
        run_id = record.run_id
        staging = os.path.join(self.journal.staging_dir, run_id)
        final_dir = os.path.join(self.runs_dir, run_id)

        # 1. Write every file to the staging folder; keep only successful ones.
        artifacts: List[ArtifactRecord] = []
        missing: List[str] = []
        writers = self._artifact_writers(task)
        try:
            os.makedirs(staging)
            staged = True
        except OSError:
            staged = False
        for artifact_type, name, write in writers:
            try:
                if not staged:
                    raise OSError("no staging folder")
                write(os.path.join(staging, name))
            except Exception as exc:
                missing.append(name)
                self.last_error = f"Failed to save {name}: {type(exc).__name__}"
                print(f"[ExperimentManager] Warning: Failed to save {name}: {type(exc).__name__}")
            else:
                artifacts.append(ArtifactRecord(
                    run_id=run_id,
                    artifact_type=artifact_type,
                    file_path=self._artifact_path(run_id, name),
                    created_at=record.timestamp,
                ))

        # 2. Make the trial recoverable, then publish the folder.
        recovery = {
            "record": to_json_serializable(record.to_dict()),
            "artifacts": [
                {"artifact_type": a.artifact_type, "file_path": a.file_path, "created_at": a.created_at}
                for a in artifacts
            ],
        }
        self._journal(run_id, run_journal.PREPARED, **recovery)
        if artifacts:
            try:
                rename_with_retry(staging, final_dir, replace=False)
            except OSError as exc:
                # The files stay in the staging folder and are not registered.
                missing = [name for _type, name, _write in writers]
                artifacts = []
                self.last_error = f"files not published: {type(exc).__name__}"
                print(f"[ExperimentManager] Warning: {run_id} {self.last_error}; kept in staging.")
            else:
                self._journal(run_id, run_journal.PUBLISHED, **recovery)

        # 3. Only a committed transaction makes the trial "saved".
        try:
            record.id = self.repo.insert_experiment(record, artifacts)
        except Exception as exc:
            if not self._is_recorded(record):
                error = f"database: {type(exc).__name__}"
                self._journal(run_id, run_journal.FAILED, error=error, **recovery)
                self._fail(run_id, f"{error}; data kept for recovery")
                return
        self._journal(run_id, run_journal.COMMITTED)
        self.last_saved_experiment = record
        receipt = SaveReceipt(
            run_id,
            STATE_SAVED_WITH_MISSING_FILES if missing else STATE_SAVED,
            missing_files=tuple(missing),
        )
        self._set_receipt(receipt)
        print(
            f"[ExperimentManager] Trial {run_id} committed to the database "
            f"(outcome {record.status}, ID {record.id}): {receipt.describe()}"
        )

    def _is_recorded(self, record: ExperimentRecord) -> bool:
        """After an error: did this exact trial reach the database anyway?"""
        try:
            stored = self.repo.get_experiment_by_run_id(record.run_id)
        except Exception:
            return False
        if stored is None or (stored.session_id, stored.timestamp) != (
            record.session_id, record.timestamp
        ):
            return False
        record.id = stored.id
        return True

    def shutdown(self, timeout: float = 5.0) -> List[str]:
        """
        Finish queued saves within ``timeout``; return the trials not confirmed.

        The saver is a daemon thread, so a stuck disk cannot block exit. An
        interrupted save is recoverable once its journal entry was prepared.
        """
        self._stop_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=max(0.0, timeout))
        with self._receipt_lock:
            pending = [r.run_id for r in self._receipts.values() if not r.final]
        return [f"trial {run_id}: save not confirmed" for run_id in pending]
