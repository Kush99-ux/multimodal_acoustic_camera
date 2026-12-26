"""
demo.recording.atomic_files
===========================
Publish files so that an interrupted write never looks complete.

Data is written to a ``.partial`` sibling, flushed to disk and renamed.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Optional

PARTIAL_SUFFIX = ".partial"

# A file-sync client or virus scanner can hold a new file briefly on Windows.
_RENAME_ATTEMPTS = 6
_RENAME_DELAY_SEC = 0.1


def rename_with_retry(
    source: str, target: str, *, replace: bool, sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Rename a file or folder, retrying a bounded number of times if it is in use."""
    for attempt in range(1, _RENAME_ATTEMPTS + 1):
        try:
            if replace:
                os.replace(source, target)
                return
            if os.path.exists(target):
                raise FileExistsError(f"Refusing to overwrite {os.path.basename(target)}.")
            os.rename(source, target)
            return
        except FileExistsError:
            raise
        except PermissionError:
            if attempt == _RENAME_ATTEMPTS:
                raise
            sleep(_RENAME_DELAY_SEC * attempt)


def write_bytes(path: str, data: bytes, *, replace: bool = True) -> None:
    """Write a complete file or raise; ``path`` never holds partial data."""
    partial = path + PARTIAL_SUFFIX
    try:
        with open(partial, "wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        rename_with_retry(partial, path, replace=replace)
    except BaseException:
        try:
            os.remove(partial)
        except OSError:
            pass
        raise


def write_json(
    path: str, payload: Any, *, cls: Optional[type] = None, indent: Optional[int] = 2,
    replace: bool = True,
) -> None:
    write_bytes(path, json.dumps(payload, indent=indent, cls=cls).encode("utf-8"), replace=replace)
