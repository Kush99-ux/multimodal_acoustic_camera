# Tests

This directory contains two different kinds of file.

## 1. Isolated automated tests (safe to run anywhere)

The modules listed in `test/__init__.py` (`SAFE_TEST_MODULES`) use mocks and
stubs only. They never open a camera, audio device, PortAudio or a network
stream, never read `config/local_settings.py`, and use temporary databases
only (never `data/experiments.db`).

Run them from the repository root with any of:

```powershell
python -m unittest -v test
```

```powershell
python -m pytest
```

`python -m unittest test` uses `test/__init__.py::load_tests`; `pytest` uses
the collection guard in the root `conftest.py`. Both load only the
allow-listed modules. CI runs the same set (`.github/workflows/quality.yml`).

To add a new isolated test, create it in `test/` and add its module name to
`SAFE_TEST_MODULES`.

## 2. Manual hardware and experiment scripts (never auto-discovered)

Every other `test_*.py` file here, plus the root-level `test_audio_acquisition.py`
and `test_music_audioframe.py`, is a manual script. Many require the UMA-16,
the ESP32-CAM, a camera stream, YOLO weights or Acoular, and some write
results. They have no import-time side effects (their work is inside `main()`)
and run only when invoked explicitly, for example:

```powershell
python -m test.test_music
```

Run them only when the hardware is connected and the effect is intended.

## Caveats

* Naming a script explicitly (`pytest test/test_music.py`) bypasses the guard
  by design.
* Bare `python -m unittest` / `python -m unittest discover` from the
  repository root is **not** a safe command: discovery imports every package
  `__init__` (for example `hardware/` and `demo/core/`), which loads
  `sounddevice` and the real configuration. Use the commands above instead.
