"""
demo.core.trace_reader
======================
Read diagnostic traces of schema version 1 and 2 in one layout.

Version 1 traces have one serial ``runner_iteration`` row per step, holding
audio, camera, sync and YOLO values together. Version 2 splits them by thread.
``read_trace`` returns version 2 rows for both: a version 1 row is split into

    runner_iteration   audio and MUSIC fields
    composition        camera, sync and overlay fields
    vision_inference   YOLO timing, when that step recorded an inference

No value is invented: fields a version 1 trace did not record stay absent,
and derived rows are marked ``"converted_from_schema": 1``. Trace files are
only read, never rewritten.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple, Union

SUPPORTED_SCHEMA_VERSIONS = (1, 2)

_COMPOSITION_PREFIXES = ("camera_", "sync_", "heatmap_overlay_")
_COMPOSITION_FIELDS = frozenset({"synchronized", "overlay_error_type"})
# Identity repeated in every derived row.
_SHARED_FIELDS = ("timestamp_monotonic", "timestamp", "runner_iteration_id")
_COMPOSITION_CONTEXT = (
    "localization_sequence_id", "audio_frame_id", "audio_timestamp", "localization_status",
)
_VISION_CONTEXT = (
    "camera_source_id", "camera_generation_id", "camera_frame_id", "camera_timestamp",
)


def _is_composition_field(key: str) -> bool:
    return key in _COMPOSITION_FIELDS or key.startswith(_COMPOSITION_PREFIXES)


def convert_v1_iteration(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Split one version 1 runner_iteration row into version 2 rows."""
    shared = {key: row[key] for key in _SHARED_FIELDS if key in row}
    marker = {"converted_from_schema": 1}
    acoustic = {
        key: value for key, value in row.items()
        if not _is_composition_field(key) and not key.startswith("yolo_")
    }
    acoustic.update(marker)
    composition = {"event": "composition", **shared, **marker}
    composition.update({key: row[key] for key in _COMPOSITION_CONTEXT if key in row})
    composition.update({key: value for key, value in row.items() if _is_composition_field(key)})
    rows = [acoustic, composition]
    # Version 1 wrote 0.0 when YOLO did not run in that step.
    if row.get("yolo_inference_duration_ms") or row.get("yolo_error_type"):
        vision = {"event": "vision_inference", **shared, **marker}
        vision.update({key: row[key] for key in _VISION_CONTEXT if key in row})
        vision.update({key: value for key, value in row.items() if key.startswith("yolo_")})
        rows.append(vision)
    return rows


def convert_rows(rows: Iterable[Dict[str, Any]]) -> Tuple[int, Iterator[Dict[str, Any]]]:
    """Return (schema version, rows in version 2 layout)."""
    items = list(rows)
    version = next(
        (int(row.get("schema_version", 1)) for row in items if row.get("event") == "recording_started"),
        1,
    )
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported diagnostic trace schema version: {version}")

    def generate() -> Iterator[Dict[str, Any]]:
        for row in items:
            if version == 1 and row.get("event") == "runner_iteration":
                yield from convert_v1_iteration(row)
            else:
                yield row

    return version, generate()


def read_trace(path: Union[str, Path]) -> Tuple[int, List[Dict[str, Any]]]:
    """Load a JSONL trace; an incomplete last line (interrupted run) is ignored."""
    rows: List[Dict[str, Any]] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number == len(lines):
                break
            raise ValueError(f"Invalid trace row at line {number}.") from None
    version, converted = convert_rows(rows)
    return version, list(converted)
