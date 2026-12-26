"""
config.redaction
================
Hide camera addresses and credentials in anything that is printed or saved.

Standard library only; importing this module never loads config.settings or
config.local_settings.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Any, Optional

NOT_CONFIGURED = "<not configured>"
_HIDDEN_HOST = "<host hidden>"
# Hosts used by the placeholders in config.settings / local_settings.example.
_PLACEHOLDER_PREFIXES = ("configure-", "<")

_URL = re.compile(r"\b[a-z][a-z0-9+.\-]*://[^\s'\"]+", re.IGNORECASE)
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_SECRET = re.compile(
    r"\b(password|passwd|pwd|token|secret|api[_-]?key|auth|authorization)\b(\s*[=:]\s*)[^\s&,;]+",
    re.IGNORECASE,
)


def redact_url(url: Optional[str]) -> str:
    """Return only the scheme and port; never host, user, path or query."""
    if not url:
        return NOT_CONFIGURED
    text = str(url)
    authority = text.split("://", 1)[-1]
    if authority.startswith(_PLACEHOLDER_PREFIXES):
        return NOT_CONFIGURED
    try:
        parsed = urllib.parse.urlsplit(text)
        port = parsed.port
        if not parsed.scheme or not parsed.netloc:
            return "<address hidden>"
    except ValueError:
        return "<address hidden>"
    return f"{parsed.scheme}://{_HIDDEN_HOST}" + (f":{port}" if port else "")


def redact_text(message: Any) -> str:
    """Redact every URL, IPv4 address and key=value secret inside a message."""
    text = _URL.sub(lambda match: redact_url(match.group(0)), str(message))
    text = _SECRET.sub(r"\1\2<hidden>", text)
    return _IPV4.sub("<address hidden>", text)
