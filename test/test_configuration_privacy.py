"""C-10: optional local settings and redaction of addresses.

config/settings.py is executed with a fake local-settings module. The real
config/local_settings.py is never imported, opened or inspected.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import runpy
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from config.redaction import NOT_CONFIGURED, redact_text, redact_url

_ROOT = Path(__file__).resolve().parents[1]
_NAMES = ("ESP32_IP", "ESP32_STREAM_URL", "MOBILE_CAMERA_URL")
_PRIVATE = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"
)


@contextlib.contextmanager
def _isolated(local, environment=None):
    """Real environment and local settings replaced; None means 'file missing'."""
    clean = {key: value for key, value in os.environ.items() if key not in _NAMES}
    clean.update(environment or {})
    with patch.dict(os.environ, clean, clear=True), \
            patch.dict(sys.modules, {"config.local_settings": local}):
        yield


def _load_settings(local, environment=None):
    spec = importlib.util.spec_from_file_location("_settings_subject", _ROOT / "config" / "settings.py")
    module = importlib.util.module_from_spec(spec)
    with _isolated(local, environment):
        spec.loader.exec_module(module)
    return module


def _local(**values):
    module = types.ModuleType("config.local_settings")
    for name, value in values.items():
        setattr(module, name, value)
    return module


class LocalSettingsTests(unittest.TestCase):
    def test_one_missing_name_keeps_the_others(self):
        values = {
            "ESP32_IP": "esp.invalid", "STREAM_URL": "http://esp.invalid/s",
            "MOBILE_CAMERA_URL": "http://phone.invalid/v",
        }
        for missing in values:
            present = {name: value for name, value in values.items() if name != missing}
            with self.subTest(missing=missing):
                settings = _load_settings(_local(**present))
                for name, value in present.items():
                    self.assertEqual(getattr(settings, name), value)
                self.assertIn("configure-", getattr(settings, missing))

    def test_missing_file_uses_placeholders(self):
        settings = _load_settings(None)
        for name in ("ESP32_IP", "STREAM_URL", "MOBILE_CAMERA_URL"):
            self.assertIn("configure-", getattr(settings, name))

    def test_environment_has_priority(self):
        settings = _load_settings(
            _local(STREAM_URL="http://local.invalid/s"), {"ESP32_STREAM_URL": "http://env.invalid/s"})
        self.assertEqual(settings.STREAM_URL, "http://env.invalid/s")

    def test_settings_report_prints_no_address(self):
        local = _local(STREAM_URL="http://user:pw@secret.invalid:81/s", ESP32_IP="192.0.2.7")
        with _isolated(local), contextlib.redirect_stdout(io.StringIO()) as out:
            runpy.run_path(str(_ROOT / "config" / "settings.py"), run_name="__main__")
        for secret in ("secret", "pw", "192.0.2.7"):
            self.assertNotIn(secret, out.getvalue())
        self.assertRegex(out.getvalue(), r"ESP32 URL\s*: configured")
        self.assertRegex(out.getvalue(), r"Mobile URL\s*: not configured")


class RedactionTests(unittest.TestCase):
    def test_url_keeps_only_scheme_and_port(self):
        self.assertEqual(
            redact_url("rtsp://user:pw@192.0.2.7:554/live?token=abc#x"), "rtsp://<host hidden>:554")
        self.assertEqual(redact_url("http://[2001:db8::1]:81/stream"), "http://<host hidden>:81")
        for value in (None, "", "http://configure-esp32-camera:81/stream", "<configure-esp32-host>"):
            self.assertEqual(redact_url(value), NOT_CONFIGURED)
        for value in ("192.0.2.7", "http://host:notaport/x", "user:pw@host"):
            self.assertEqual(redact_url(value), "<address hidden>")

    def test_text_hides_urls_addresses_and_secrets(self):
        text = redact_text(OSError(
            "open http://user:pw@cam.invalid:81/s?key=1 failed at 192.0.2.7 password=hunter2 token: abc"))
        for secret in ("user", "pw", "cam.invalid", "key=1", "192.0.2.7", "hunter2", "abc"):
            self.assertNotIn(secret, text)
        self.assertIn("failed at", text)
        self.assertEqual(redact_text("Mode 4: 12.5 deg, v1.2.3"), "Mode 4: 12.5 deg, v1.2.3")


class ActiveSourceTests(unittest.TestCase):
    def test_no_private_address_in_active_code_or_documentation(self):
        files = [_ROOT / "README.md", _ROOT / "MANUAL_TESTING.md"]
        for folder in ("acoustic", "demo", "docs", "fusion", "hardware", "pipeline", "test", "vision"):
            files += [p for p in (_ROOT / folder).rglob("*") if p.suffix in (".py", ".md")]
        # Named files only: config/local_settings.py must not be opened.
        files += [_ROOT / "config" / n for n in ("settings.py", "redaction.py", "local_settings.example.py")]
        offenders = []
        for path in files:
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if _PRIVATE.search(line):
                    offenders.append(f"{path.relative_to(_ROOT)}:{number}")  # never the address
        self.assertEqual(offenders, [])

    def test_displayed_urls_are_redacted(self):
        for name in ("demo/app.py", "demo/core/runner.py", "hardware/devices.py"):
            text = (_ROOT / name).read_text(encoding="utf-8")
            with self.subTest(file=name):
                self.assertIsNone(re.search(r"\{(?:self\.)?(?:\w+\.)*(?:stream_url|STREAM_URL|url)\}", text))


if __name__ == "__main__":
    unittest.main()
