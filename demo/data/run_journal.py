"""
demo.data.run_journal
=====================
Atomic run-ID reservation and crash journal for validation trials (C-24).

One small file per run ID, ``<runs>/.journal/H-070.json``, created with
O_CREAT | O_EXCL. The operating system lets exactly one thread or process
create it, so two trials can never hold the same ID. Reservations are never
deleted: an ID whose save failed is not reused, and its files stay untouched.

The file also records how far a save got:

    reserved      ID taken, nothing published
    prepared      record stored here; artifacts about to be published
    published     artifacts are in <runs>/<run ID>/, database commit pending
    committed     database transaction confirmed
    failed        not in the database; see "error"

After a crash, entries that are neither committed nor present in the database
can be listed and completed with demo.data.recover_runs.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List

from demo.recording.atomic_files import write_json

RESERVED = "reserved"
PREPARED = "prepared"
PUBLISHED = "published"
COMMITTED = "committed"
FAILED = "failed"

_RUN_ID = re.compile(r"^([HV])-(\d+)$")
_MAX_ATTEMPTS = 10_000


def run_prefix(test_type: str) -> str:
    return "H" if test_type.lower().startswith("h") else "V"


class RunJournal:
    def __init__(self, runs_dir: str) -> None:
        self.runs_dir = os.path.abspath(runs_dir)
        self.journal_dir = os.path.join(self.runs_dir, ".journal")
        self.staging_dir = os.path.join(self.runs_dir, ".staging")

    def _path(self, run_id: str) -> str:
        return os.path.join(self.journal_dir, f"{run_id}.json")

    def _highest_known(self, prefix: str) -> int:
        """Highest number used by a run folder, staging folder or reservation."""
        highest = 0
        for folder in (self.runs_dir, self.staging_dir, self.journal_dir):
            try:
                names = os.listdir(folder)
            except FileNotFoundError:
                continue
            for name in names:
                match = _RUN_ID.match(name[:-5] if name.endswith(".json") else name)
                if match and match.group(1) == prefix:
                    highest = max(highest, int(match.group(2)))
        return highest

    def reserve(self, prefix: str, database_highest: int = 0) -> str:
        """
        Reserve and return the next free run ID.

        The scan only chooses where to start; exclusive creation decides.
        """
        os.makedirs(self.journal_dir, exist_ok=True)
        number = max(int(database_highest), self._highest_known(prefix))
        for _ in range(_MAX_ATTEMPTS):
            number += 1
            run_id = f"{prefix}-{number:03d}"
            try:
                descriptor = os.open(self._path(run_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump({
                    "run_id": run_id, "state": RESERVED,
                    "reserved_at": datetime.now().isoformat(),
                }, output)
            return run_id
        raise RuntimeError("No free run ID could be reserved.")

    def write(self, run_id: str, state: str, **fields: Any) -> None:
        """Replace one entry atomically."""
        write_json(self._path(run_id), {
            "run_id": run_id, "state": state, "updated_at": datetime.now().isoformat(), **fields,
        })

    def entries(self) -> List[Dict[str, Any]]:
        """All entries; a torn reservation file is reported as plain reserved."""
        try:
            names = sorted(os.listdir(self.journal_dir))
        except FileNotFoundError:
            return []
        result = []
        for name in names:
            if not name.endswith(".json") or not _RUN_ID.match(name[:-5]):
                continue
            try:
                with open(os.path.join(self.journal_dir, name), encoding="utf-8") as source:
                    entry = json.load(source)
                if not isinstance(entry, dict):
                    raise ValueError
            except (OSError, ValueError):
                entry = {"state": RESERVED}
            entry["run_id"] = name[:-5]
            result.append(entry)
        return result

    def unrecorded(self) -> List[Dict[str, Any]]:
        """Entries holding a complete record that were never marked committed."""
        return [
            entry for entry in self.entries()
            if entry.get("state") != COMMITTED and isinstance(entry.get("record"), dict)
        ]
