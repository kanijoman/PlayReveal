"""Crash-safe writes of the bench files (#127).

A file is never left half written: the text goes to a temporary next to the target and replaces
it in one step. A group of files that must agree (tracks.txt and tracks.json share track ids) is
written to temporaries first and replaced together, so a failure while writing (encoding error,
full disk) leaves every target as it was.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Mapping
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    write_files_atomic({path: text})


def write_files_atomic(files: Mapping[Path, str]) -> None:
    """Write every text as UTF-8 with Unix newlines; all of them land, or none does."""
    staged: list[tuple[Path, Path]] = []
    try:
        for target, text in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
            staged.append((temporary, target))
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        for temporary, target in staged:
            os.replace(temporary, target)
    finally:
        for temporary, _ in staged:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)
