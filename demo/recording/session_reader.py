"""
demo.recording.session_reader
=============================
Read session recordings and recover interrupted ones. Source files are only
ever opened for reading.

Formats:
    session_*.json            older single-document recordings
    session_*.jsonl           header, frame and footer rows (schema version 2)
    *.jsonl.partial           interrupted session or diagnostic recording

Recover a partial file into ``<name>_recovered.jsonl`` next to it:

    python -m demo.recording.session_reader "<file>.jsonl.partial"
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from demo.recording.atomic_files import PARTIAL_SUFFIX, rename_with_retry

SESSION_SCHEMA_VERSION = 2


@dataclass
class SessionRecording:
    header: Dict[str, Any]
    frames: List[Dict[str, Any]]
    footer: Optional[Dict[str, Any]]
    # True only when a footer written by the recorder itself was found.
    complete: bool
    invalid_line_count: int = 0
    schema_version: int = SESSION_SCHEMA_VERSION


@dataclass
class RecoveryResult:
    output_path: str
    record_count: int
    invalid_line_count: int
    footer_found: bool = field(default=False)


def iter_rows(path: Union[str, Path]) -> Iterator[Tuple[Optional[Dict[str, Any]], bytes]]:
    """Yield (row, raw line); row is None for a torn or invalid line."""
    with open(path, "rb") as source:
        for raw in source:
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except ValueError:
                value = None
            # A record cut short is never a valid JSON object, so a last line
            # that only lost its newline is still complete.
            yield (value if isinstance(value, dict) else None), raw


def read_session(path: Union[str, Path]) -> SessionRecording:
    """Load a recording of either format; partial files are reported as incomplete."""
    path = Path(path)
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        header = {key: value for key, value in payload.items() if key != "frames"}
        return SessionRecording(header, list(payload["frames"]), None, True, 0, 1)
    header: Dict[str, Any] = {}
    footer = None
    frames: List[Dict[str, Any]] = []
    invalid = 0
    for row, _raw in iter_rows(path):
        kind = row.get("record_type") if row is not None else None
        if kind == "frame":
            frames.append({key: value for key, value in row.items() if key != "record_type"})
        elif kind == "session_header":
            header = row
        elif kind == "session_footer":
            footer = row
        else:
            invalid += 1
    complete = bool(footer and footer.get("complete"))
    return SessionRecording(header, frames, footer, complete, invalid)


def recover_partial(
    path: Union[str, Path], output_path: Optional[Union[str, Path]] = None,
) -> RecoveryResult:
    """
    Copy every complete row of an interrupted recording into a new file.

    The original is never modified and an existing output is never replaced.
    """
    source = os.path.abspath(str(path))
    if not source.endswith(PARTIAL_SUFFIX):
        raise ValueError("Only .partial recordings need recovery.")
    if output_path is None:
        stem, extension = os.path.splitext(source[: -len(PARTIAL_SUFFIX)])
        output = f"{stem}_recovered{extension or '.jsonl'}"
    else:
        output = os.path.abspath(str(output_path))
    if os.path.exists(output):
        raise FileExistsError(f"Refusing to overwrite {os.path.basename(output)}.")
    working = output + PARTIAL_SUFFIX
    if os.path.normcase(working) == os.path.normcase(source):
        raise ValueError("Choose an output name different from the original recording.")

    records = invalid = 0
    footer_found = is_trace = False
    with open(working, "xb") as target:
        try:
            for row, raw in iter_rows(source):
                if row is None:
                    invalid += 1
                    continue
                is_trace = is_trace or "event" in row
                footer_found = footer_found or (
                    row.get("record_type") == "session_footer"
                    or row.get("event") == "recording_stopped"
                )
                if row.get("record_type") == "session_footer":
                    continue  # replaced by the recovery footer below
                target.write(raw.rstrip(b"\r\n") + b"\n")
                if row.get("record_type") == "frame" or "event" in row:
                    records += 1
            summary = {
                ("event" if is_trace else "record_type"): (
                    "recording_recovered" if is_trace else "session_footer"
                ),
                "complete": False,
                "recovered": True,
                "recovered_from": os.path.basename(source),
                "record_count": records,
                "invalid_line_count": invalid,
                "original_footer_found": footer_found,
            }
            target.write((json.dumps(summary, separators=(",", ":")) + "\n").encode("utf-8"))
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            target.close()
            os.remove(working)
            raise
    if records == 0:
        os.remove(working)
        raise ValueError("No complete record was found; nothing was recovered.")
    rename_with_retry(working, output, replace=False)
    return RecoveryResult(output, records, invalid, footer_found)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recover complete records from an interrupted .partial recording."
    )
    parser.add_argument("partial_file")
    parser.add_argument("--output", default=None, help="New file to create (never overwritten)")
    args = parser.parse_args(arguments)
    try:
        result = recover_partial(args.partial_file, args.output)
    except (OSError, ValueError) as exc:
        print(f"Recovery failed: {exc}")
        return 1
    print(
        f"Recovered {result.record_count} records ({result.invalid_line_count} damaged lines "
        f"skipped) to {result.output_path}. The original file was not changed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
