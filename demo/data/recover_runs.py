"""
demo.data.recover_runs
======================
Finish validation trials whose database commit never happened (for example
after a crash between publishing the files and committing the transaction).

    python -m demo.data.recover_runs              list only; changes nothing
    python -m demo.data.recover_runs --apply      insert the listed trials

Only missing trials are inserted. Existing database rows and run folders are
never changed. Close the application before using --apply.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from demo.data.database import ExperimentDatabase
from demo.data.models import ArtifactRecord, ExperimentRecord
from demo.data.repository import ExperimentRepository
from demo.data.run_journal import COMMITTED, RunJournal
from demo.recording.atomic_files import rename_with_retry


def _recorded_ids(database_path: str) -> set:
    """Read run IDs through a read-only connection."""
    if not os.path.isfile(database_path):
        return set()
    connection = sqlite3.connect(f"{Path(database_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        return {row[0] for row in connection.execute("SELECT run_id FROM experiments;")}
    finally:
        connection.close()


def find_unrecorded(journal: RunJournal, database_path: str) -> List[Dict[str, Any]]:
    recorded = _recorded_ids(database_path)
    return [entry for entry in journal.unrecorded() if entry["run_id"] not in recorded]


def _existing_artifacts(entry: Dict[str, Any], project_root: str) -> List[ArtifactRecord]:
    """Artifacts listed in the journal whose files are really present."""
    result = []
    for item in entry.get("artifacts", []):
        path = item["file_path"]
        absolute = path if os.path.isabs(path) else os.path.join(project_root, path)
        if os.path.isfile(absolute):
            result.append(ArtifactRecord(
                run_id=entry["run_id"], artifact_type=item["artifact_type"],
                file_path=path, created_at=item["created_at"],
            ))
    return result


def recover(repository: ExperimentRepository, journal: RunJournal, entry: Dict[str, Any]) -> int:
    """Insert one unrecorded trial; return the number of files registered."""
    run_id = entry["run_id"]
    staging = os.path.join(journal.staging_dir, run_id)
    final_dir = os.path.join(journal.runs_dir, run_id)
    # Interrupted before publication: the listed files were complete in staging.
    if entry.get("artifacts") and os.path.isdir(staging) and not os.path.exists(final_dir):
        rename_with_retry(staging, final_dir, replace=False)
    values = {key: value for key, value in entry["record"].items() if key != "id"}
    artifacts = _existing_artifacts(entry, repository.project_root)
    repository.insert_experiment(ExperimentRecord(**values), artifacts)
    journal.write(run_id, COMMITTED, recovered=True)
    return len(artifacts)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="List or finish trials missing from the database.")
    parser.add_argument("--database", default=str(root / "data" / "experiments.db"))
    parser.add_argument("--runs-dir", default=str(root / "data" / "runs"))
    parser.add_argument("--apply", action="store_true", help="Insert the listed trials")
    args = parser.parse_args(arguments)

    if not os.path.isfile(args.database):
        print("The database file does not exist; nothing was changed.")
        return 1
    journal = RunJournal(args.runs_dir)
    entries = find_unrecorded(journal, args.database)
    if not entries:
        print("No unrecorded trials.")
        return 0
    for entry in entries:
        print(f"{entry['run_id']}: {entry['state']} ({entry.get('error', 'interrupted')})")
    if not args.apply:
        print("Nothing was changed. Use --apply to insert these trials.")
        return 0
    failed = 0
    repository = ExperimentRepository(ExperimentDatabase(args.database))
    for entry in entries:
        try:
            files = recover(repository, journal, entry)
            print(f"{entry['run_id']}: recorded with {files} file(s).")
        except Exception as exc:
            failed += 1
            print(f"{entry['run_id']}: NOT recorded ({type(exc).__name__}: {exc})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
