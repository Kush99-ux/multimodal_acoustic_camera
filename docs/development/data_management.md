# Data management

How experiment data, recordings and generated files are stored, and what still needs a decision by the project owner.

## What Git tracks today

`data/experiments.db` and 345 files under `data/runs/` were committed before the ignore rules existed. **`.gitignore` does not remove or stop tracking files that are already tracked.** It only hides files that were never added. As a result:

- `data/experiments.db` appears as modified after every application start, including `--simulate` and `--headless-frames`, because start-up migrates the schema and records a session row.
- Changes to the 345 tracked run files still show up in `git status`.
- New run folders are ignored, so newer trials exist **only on this computer** unless they are backed up.

Nothing in this document has been executed. The tracked files are unchanged.

## Options for the tracked data (owner decision)

| Option | Effect | Cost |
|---|---|---|
| A. Keep as is | Historical evidence stays in the repository | The database is modified by every run; avoid `git add -A` |
| B. Stop tracking, keep local files | Clean status; data stays on this computer | New clones no longer receive the data, so a backup is needed first |
| C. Publish a fixed archive, then B | Citable, read-only evidence | Choose a location and review the contents for private data |

Recommended: C, or B if the data will not be published. Commands for B, after a verified backup and as a separate reviewed commit:

```powershell
git rm --cached data/experiments.db
```

```powershell
git rm -r --cached data/runs
```

`--cached` keeps the files on disk in this checkout. Other checkouts that pull the commit **will delete** their tracked copies. Neither command removes data from earlier commits; changing history is a separate operation that needs its own approval.

## Where files are written

| Location | Content | Written by |
|---|---|---|
| `data/experiments.db` | Sessions, trials, artifact index | Every application start; each saved trial |
| `data/runs/<run ID>/` | `summary.json`, images, telemetry, heatmap of one trial | Background saver |
| `data/runs/.journal/<run ID>.json` | Run-ID reservation and save progress | Background saver; reservation at trial end |
| `data/runs/.staging/<run ID>/` | Files not yet published, or kept after a failed publication | Background saver |
| `scratch/demo_results/session_*.jsonl` | Session recordings (`R`) | Session recording thread |
| `scratch/demo_results/snapshot_*` | Snapshots (`S`) | GUI thread |
| `scratch/diagnostics/*.jsonl` | Diagnostic traces (`D`) | Separate diagnostic thread |
| `data/exports/`, `data/backups/` | Exports (`E`) and database backups | GUI thread / repository API |

`--output-dir` changes only the snapshot and session location. There is no option for another database path: use a separate checkout for experiments that must not touch the tracked database.

## Session recordings

A recording is JSON Lines: a `session_header`, one `frame` row per published snapshot, and a `session_footer` with record, drop and error counts and the stop reason.

- While it is open or being finalized, the file is named `session_….jsonl.partial`. Only a complete recording gets the name without `.partial`.
- At most `SESSION_RECORDING_QUEUE_CAPACITY` records wait for the disk. When the queue is full, records are dropped and counted, never waited for.
- Recording stops at `SESSION_RECORDING_MAX_BYTES` and the application reports it. A record is roughly 4.6 KB, so the default of 1 GB holds over 200,000 records. Both values are engineering limits, not measurements.
- On exit the application waits up to 5 seconds. If the file cannot be completed, the `.partial` file stays.

Recover an interrupted recording (session or diagnostic) into a new `…_recovered.jsonl` file. The original is never changed:

```powershell
.venv\Scripts\python.exe -m demo.recording.session_reader "<path to file>.jsonl.partial"
```

The same module's `read_session()` also reads the older single-document `session_*.json` files. Data that was still in memory or in the operating system's cache when the power failed cannot be recovered.

## Trials

Displayed state after a guided test:

| State | Meaning |
|---|---|
| Saving... | Collected and queued; not yet stored |
| Saved to database | Transaction committed and every file written |
| Saved; missing files | Transaction committed; the named files are missing and not registered |
| NOT SAVED (reason) | No database record |

Run IDs are reserved by creating the journal file exclusively, so two trials cannot share an ID even in two processes using the same folder. An ID is never reused, including after a failed save, so gaps in the numbering are normal. Keep `.journal` together with `data/runs`. Two computers writing to separately synchronized copies of the folder are **not** protected from choosing the same ID.

If a save was interrupted, the next start prints the affected run IDs. List them without changing anything:

```powershell
.venv\Scripts\python.exe -m demo.data.recover_runs
```

Insert them, with the application closed:

```powershell
.venv\Scripts\python.exe -m demo.data.recover_runs --apply
```

This adds missing rows only. It never alters existing rows or run folders.

Differences to keep in mind when comparing trials:

- `sync_percentage` and the timestamp differences are empty when synchronization was not measured. Earlier records may contain 100 % / 0.0 ms placeholders; they were not altered.
- Records with `execution_model: independent_cadence_v1` were made after acoustic processing stopped waiting for YOLO.
- `camera_projection` lists the camera source and field of view used for pixel errors. Records without it predate this field.

## Backups

The repository folder is inside OneDrive. Synchronization is not a backup: a deletion or a damaged database is synchronized too, and copying an open SQLite database can produce an inconsistent file. Use `ExperimentRepository.backup_database()`, which uses SQLite's backup API, or copy `data/` while the application is closed. Keep one copy outside the synchronized folder.

## Private data

- Camera addresses belong in environment variables or the ignored `config/local_settings.py`. Console output shows only the scheme and port of a camera URL. OpenCV/FFmpeg writes its own messages directly to the console and these are not filtered, so check a console log before sharing it.
- `scratch/`, `reference_original/`, the report generators under `scratch/report_generation/` and earlier commits still contain private camera addresses. They were left unchanged on purpose as historical material. Review them with the [public release checklist](public_release_checklist.md) before publishing the repository.
- Run folders contain camera images. Review them for people and locations before sharing.
