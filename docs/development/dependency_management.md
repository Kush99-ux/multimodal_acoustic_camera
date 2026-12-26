# Dependency management

The repository has a pinned `requirements.txt` snapshot and three unpinned dependency input groups. They serve different purposes; none is a verified lock file or a clean-install guarantee.

## Dependency groups

| File | Purpose | Contents and boundary |
|---|---|---|
| `requirements.txt` | Existing pinned environment snapshot. | Retained as-is; contains many transitive packages and does not declare all direct active imports. |
| `requirements-runtime.txt` | Direct package inputs for the active desktop runtime. | Acoular, NumPy, OpenCV, SciPy, sounddevice, PyTorch, and Ultralytics. PyTorch wheels depend on operating system and accelerator choice. |
| `requirements-benchmark.txt` | Runtime packages plus plotting for synthetic benchmark tooling. | Includes `requirements-runtime.txt` and Matplotlib. Benchmark programs write output; inspect and isolate them before execution. |
| `requirements-reporting.txt` | Optional PDF authoring/inspection tools. | ReportLab and pypdf only; it is not a complete reproduction environment for every historical report generator. |

Do not install all four files together without first defining the intended environment. The new files are unpinned inputs and their dependency resolution has not been tested. The existing pinned file is an environment snapshot, not proof of a portable or complete lock.

## Python and platform compatibility

The source uses Python 3.10+ syntax. Python 3.12 is used by the documented/manual development setup, but runtime, benchmark, and reporting dependency compatibility has not been established as a full OS/Python matrix. A successful static test under one interpreter does not prove that the complete application can be installed or run there.

The active application imports NumPy, OpenCV, SciPy, sounddevice/PortAudio, Acoular, PyTorch and Ultralytics through its runtime path. Optional benchmark plotting imports Matplotlib. Report-generation and PDF-inspection tools use ReportLab and pypdf. The saved `requirements.txt` also includes transitive packages; avoid treating those transitive entries as a substitute for declaring direct imports.

## Isolated verification plan

For a reproducibility check, use a new virtual environment in a disposable checkout. Record OS, Python version, package versions, accelerator selection and model-weight identity. Resolve/install one intended group at a time, then run only inspected safe tests. Application construction initializes and migrates the configured SQLite database and starts a session; use an isolated database before any application launch. Do not run benchmark or report generators in the source tree because they can write results.

Example setup for a new environment, not a verified installation result:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-runtime.txt
```

Select the PyTorch distribution using the official installation guidance for the target platform. Do not overwrite or repair an existing `.venv` as part of dependency verification.

## Packaging work deferred

No `pyproject.toml`, platform-specific lock file, or generated lock artifact is included. The project imports multiple top-level packages from the repository root and uses platform-specific heavyweight dependencies. First define supported host configurations and reproduce the install in isolated environments; then capture a resolved, reviewed dependency set and hashes.

The GitHub Actions workflow compiles source, runs standard-library AST contracts, installs NumPy and OpenCV headless, and runs the allowlisted isolated suite. It does not verify real device access, full runtime dependencies, live model loading or physical calibration.

## Related pages

- [System architecture](../architecture/system_architecture.md)
- [Public release checklist](public_release_checklist.md)
- [Manual setup and validation](../../MANUAL_TESTING.md)
