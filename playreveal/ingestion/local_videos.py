"""The videos that are already in the computer: they are analysed where they are, without a copy (#223)."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".ts", ".m2ts", ".mts", ".webm", ".flv"})


@dataclass(frozen=True)
class LocalVideo:
    path: Path
    size_bytes: int
    modified: datetime

    @property
    def name(self) -> str:
        return self.path.name


def local_videos(folders: Iterable[Path]) -> list[LocalVideo]:
    """Those of *folders* and of the folders right inside them, from the last one. What cannot be read is left out."""
    found: dict[Path, LocalVideo] = {}
    for folder in folders:
        for path in _files(folder, deeper=True):
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            try:
                real, about = path.resolve(), path.stat()
            except OSError as why:
                logger.warning("%s is left out: %s", path, why)
                continue
            if about.st_size:
                found[real] = LocalVideo(real, about.st_size, datetime.fromtimestamp(about.st_mtime, UTC))
    return sorted(found.values(), key=lambda one: (one.modified, one.name), reverse=True)


def _files(folder: Path, *, deeper: bool) -> Iterator[Path]:
    try:
        inside = list(folder.iterdir())
    except OSError:  # it is not there, or it is not ours to read
        return
    for path in inside:
        if path.is_file():
            yield path
        elif deeper and path.is_dir():
            yield from _files(path, deeper=False)
