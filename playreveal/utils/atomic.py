"""Crash-safe writes of the bench files (#127).

A file is never left half written: the text goes to a temporary next to the target and replaces
it in one step. A group of files that must agree (tracks.txt and tracks.json share track ids) is
written to temporaries first, so a failure while writing (encoding error, full disk) leaves every
target as it was, and replaced one after another: if a replacement fails (a file another program
holds open) the ones already done are put back.
"""

from __future__ import annotations

import contextlib
import os
import uuid
from collections.abc import Mapping
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    write_files_atomic({path: text})


def write_bytes_atomic(path: Path, content: bytes) -> None:
    """Write a binary file whole or not at all: a write cut short leaves what there was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_for(path)
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def _temporary_for(target: Path) -> Path:
    return target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")


def write_files_atomic(files: Mapping[Path, str]) -> None:
    """Write every text as UTF-8 with Unix newlines; all of them land, or none does."""
    staged: list[tuple[Path, Path]] = []
    try:
        for target, text in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = _temporary_for(target)
            staged.append((temporary, target))
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
        _publish(staged)
    finally:
        for temporary, _ in staged:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)


def _publish(staged: list[tuple[Path, Path]]) -> None:
    """Replace each target by its temporary; if one fails, put back the targets already replaced."""
    before = {target: target.read_bytes() if target.is_file() else None for _, target in staged}
    done: list[Path] = []
    try:
        for temporary, target in staged:
            os.replace(temporary, target)
            done.append(target)
    except BaseException as err:
        for target in reversed(done):
            try:
                _put_back(target, before[target])
            except OSError as restore_error:  # the failure that matters stays the first one
                err.add_note(f"could not put {target.name} back: {restore_error}")
        raise


def _put_back(target: Path, content: bytes | None) -> None:
    """Return *target* to what it held; None means it did not exist."""
    if content is None:
        target.unlink(missing_ok=True)
        return
    write_bytes_atomic(target, content)
