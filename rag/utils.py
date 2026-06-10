"""Small shared utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, obj: Any, *, indent: int | None = 2) -> None:
    """Write JSON atomically: write to a temp file, then os.replace into place.
    A process killed mid-write can no longer truncate/corrupt the target file
    (os.replace is atomic on both Windows and POSIX)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)
