# Outstanding validation and known limitations (Phases 4 and 5)

The development of Phases 4 and 5 was checked with isolated software tests only. A first physical session on 19 December 2026 gave qualitative observations but no measurements; see the [hardware validation log](hardware_validation_log.md). Everything below is open until it is measured on the real system.

## Record of an isolation fault during testing

During earlier test runs a test imported `config/local_settings.py` and initialized `sounddevice` by accident. No settings values were inspected, printed or stored. The cause was a mock given as a dotted module name, which imported the real audio module. It was replaced by patching the already loaded object, and later runs used import, file, network and PortAudio guards that also apply to child processes.

## Known limitations

- **Hung YOLO inference.** A call that never returns cannot be cancelled. Its thread is a daemon, so shutdown normally continues without it, but if native code hangs while holding Python's global lock, the process cannot exit until that call returns. A clean shutdown is therefore not guaranteed. The application prints `Shutdown incomplete` with the reason instead of `Shutdown complete` when work was left unfinished.
- **Stuck disk.** Recordings and trials are given a limited time at exit. Unfinished files remain as `.partial`, in `.staging` or in the run journal. Trials still waiting in memory are lost and are named on the console.
- **Snapshots and exports** (`S`, `E`) still run on the GUI thread and can pause the display.
- **Phone field of view** is not configured. Overlay positions on the phone image are approximate and labelled as such.
- **Update rate.** The expected 12–13 MUSIC results per second is an estimate, not a measurement.

## Physical validation still required

Steps for mapping, localization, YOLO load and timestamps are in [hardware test procedures](hardware_test_procedures.md).

| Area | Check |
|---|---|
| Rates | Measure MUSIC, camera, YOLO and display rates for at least 10 minutes with the array and camera connected |
| Latency | Measure sound-to-display delay with an external reference |
| YOLO load | Compare the MUSIC rate and audio overflow counts with YOLO on and off |
| Camera recovery | Unplug and restart each camera; confirm automatic retries, `T`, and `V` in both directions |
| Audio recovery | Unplug and reconnect the array; confirm automatic recovery and `A` |
| Shutdown | Exit while a camera is unreachable, during a recording, and directly after a trial; check for leftover processes |
| Recording | Record for at least 30 minutes; check dropped records, file size and the footer |
| Recovery | End the process from Task Manager while recording, then recover the `.partial` file |
| Trials | Run horizontal and vertical trials; compare the displayed state, the database row and the run folder |
| Camera field of view | Measure horizontal and vertical field of view **of the streamed image** for the ESP32-CAM and the phone. Orientation, zoom, resolution and stabilization change it |
| Projection | Compare marker, heatmap and known target positions at the center and near the edges |
| Geometry | Confirm channel order, array orientation and the empirical −6° elevation reference |

To set a measured phone value, replace `None` for `"mobile"` in `CAMERA_FOV_BY_SOURCE` (`config/settings.py`). Do not change `CAMERA_FOV_H` or `CAMERA_FOV_V`: they define the MUSIC search grid.
