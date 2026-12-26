# Unused and script-only components

Found by searching the active code for references. Nothing here was deleted. Removing any item needs its own review.

## Not shown by the application

| Component | Status |
|---|---|
| `demo/panels/architecture_panel.py`, `roadmap_panel.py` | Former modes 9 and 10. Exported by `demo/panels/__init__.py`, never created by `demo/app.py`. Their text describes an older design. |
| `demo/panels/telemetry_panel.py` (`TelemetrySidebar`) | Exported, never created by `demo/app.py`. |

## Used only by scripts and manual tests

| Component | Used by |
|---|---|
| `pipeline/` | Manual scripts in `test/` and `scratch/` |
| `vision/pipeline.py`, `vision/stream.py` | `pipeline/`, manual scripts |
| `fusion/engine.py` | `pipeline/`, manual scripts |
| `DemoPipelineRunner.step()` | Serial compatibility path; used by tests, not by the application |

Keep these while the scripts are used.

## Settings that no active module reads

`CAMERA_SENSOR`, `BIT_DEPTH`, `ARRAY_*`, `ATTENUATION_POWER`, `MIN_FREQUENCY`, `MAX_FREQUENCY`, `GRID_Z`, `GRID_RESOLUTION`, `WINDOW_NAME`, `DISPLAY_FPS`, `DISPLAY_SEGMENTATION`, `DISPLAY_ACOUSTIC_OVERLAY`, `DISPLAY_BOUNDING_BOXES`, `LOG_LEVEL`, `SAVE_*`, `APPLY_CHANNEL_MAPPING`, `TARGET_PLATFORM`, `SUPPORTED_FUTURE_PLATFORMS`, `ESP32_IP`.

Changing them has no effect on the application. Scripts may still read some of them. `GRID_X_*`, `GRID_Y_*`, `GRID_INCREMENT` and `MUSIC_SMOOTHING` are imported in `acoustic/` but not used there; `acoustic/` was not changed in this phase.
