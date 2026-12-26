"""
Test package for the Real-Time Multimodal Acoustic Camera.

Only the modules in SAFE_TEST_MODULES are isolated automated tests: they use
mocks/stubs, never open a camera, audio device or PortAudio, never import
config/local_settings.py and only use temporary databases.

Every other ``test_*.py`` file in this directory is a manual hardware or
experiment script (see test/README.md). Those scripts are excluded from
automated discovery by:

* ``load_tests`` below  -> ``python -m unittest test`` and
                           ``python -m unittest discover -s test -t .``
* ../conftest.py        -> ``pytest`` (reads this list without importing
                           anything else)

SAFE_TEST_MODULES must stay a plain literal tuple: conftest.py reads it with
``ast.literal_eval`` so pytest never imports project code to decide what is
safe.
"""

SAFE_TEST_MODULES = (
    "test_app_loop",
    "test_audio_buffer",
    "test_camera_fov",
    "test_camera_lifecycle",
    "test_camera_status_text",
    "test_camera_supervisor",
    "test_configuration_privacy",
    "test_experiment_sync_stats",
    "test_geometry_authority",
    "test_music_diagnostics",
    "test_overlay_projection",
    "test_peak_diagnostics",
    "test_persistence_failure",
    "test_phase4_interfaces",
    "test_pipeline_threads",
    "test_rate_meter",
    "test_runner_result_freshness",
    "test_runtime_diagnostics",
    "test_scientific_labels",
    "test_session_recording",
    "test_snapshot_composer",
    "test_static_contracts",
    "test_test_isolation",
    "test_trial_persistence",
)


def load_tests(loader, standard_tests, pattern):
    """Load only the isolated test modules (never the hardware scripts)."""
    names = [f"{__name__}.{module}" for module in SAFE_TEST_MODULES]
    return loader.loadTestsFromNames(names)
