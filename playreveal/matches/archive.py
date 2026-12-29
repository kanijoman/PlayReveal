"""The matches of FEB and FBCYL, from BasketLab's archive: a private repository with a file per competition, one match document a line.

What is read is kept in disk. A competition is kept under the hash that the list of the archive gives, so it is asked for again
only when it has changed; without network, what there is still serves.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import logging
import re
import subprocess
import time
import zlib
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from playreveal.config_matches import MatchesConfig
from playreveal.matches.documents import Document, read_match, read_summary, unwrap
from playreveal.matches.models import (
    Competition,
    Match,
    MatchNotFoundError,
    MatchSourceError,
    MatchSummary,
)
from playreveal.utils.atomic import write_bytes_atomic

logger = logging.getLogger(__name__)

_LIST, _LABELS = "archive.json", "COLLECTION_META.jsonl.gz"
# FBCYL_<competition>-<group>_G<number>_<year>_: the dash that parts them has no space (`_`) after it
_FBCYL = re.compile(r"FBCYL_(?P<name>.+?)_?-(?P<group>[^_].*?)(?:_G\d+)?_(?P<year>\d{4})_?$")


def read_from_github(path: str, cfg: MatchesConfig) -> bytes:
    """A file of the archive, with the session that the user has in `gh`: no key of theirs goes through here. OSError if it cannot be."""
    command = ["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{cfg.archive_repo}/contents/{quote(path)}"]
    try:
        done = subprocess.run(command, capture_output=True, timeout=cfg.download_timeout_s, check=False)
    except FileNotFoundError as exc:
        raise OSError("GitHub CLI (gh) is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise OSError(f"GitHub has not answered in {cfg.download_timeout_s:.0f} s") from exc
    if done.returncode != 0:
        raise OSError(done.stderr.decode("utf-8", "replace").strip() or f"gh ended with code {done.returncode}")
    return done.stdout


class BasketLabArchive:
    """A `MatchSource`."""

    def __init__(self, cfg: MatchesConfig, read: Callable[[str], bytes] | None = None) -> None:
        self._cfg = cfg
        self._read = read or (lambda path: read_from_github(path, cfg))

    def competitions(self) -> list[Competition]:
        labels = {one["_id"]: one for one in _lines(self._recent(_LABELS, self._cfg.list_max_age_s))}
        listed = [_competition(entry, labels.get(entry["name"], {})) for entry in self._listed()]
        return sorted(listed, key=lambda one: (one.name, one.season, one.group))

    def matches(self, competition_id: str) -> list[MatchSummary]:
        found = []
        for document in self._documents(competition_id):
            try:
                found.append(read_summary(document))
            except ValueError as exc:
                logger.warning("A match of %s is left out: %s", competition_id, exc)
        return sorted(found, key=lambda one: (one.date or datetime.min, one.code), reverse=True)

    def match(self, competition_id: str, code: str) -> tuple[Match, Document]:
        for document in self._documents(competition_id):
            if str(unwrap(document.get("_id"))) == code:
                try:
                    return read_match(document), unwrap(document)
                except ValueError as exc:
                    raise MatchSourceError(str(exc)) from exc
        raise MatchNotFoundError(f"There is no match {code} in {competition_id}")

    def _listed(self, max_age_s: float | None = None) -> list[dict[str, Any]]:
        content = self._recent(_LIST, self._cfg.list_max_age_s if max_age_s is None else max_age_s)
        try:
            listed: list[dict[str, Any]] = json.loads(content)["collections"]
        except ValueError as exc:
            raise MatchSourceError(f"The list of the archive is damaged: {exc}") from exc
        return listed

    def _documents(self, competition_id: str) -> Iterator[Document]:
        content = self._competition_file(competition_id, self._listed())
        if content is None:  # published again since the list was read
            content = self._competition_file(competition_id, self._listed(max_age_s=0.0))
        if content is None:
            raise MatchSourceError(f"The file of {competition_id} is not the one that the archive says")
        return _lines(content)

    def _competition_file(self, competition_id: str, listed: list[dict[str, Any]]) -> bytes | None:
        """None if what the archive gives is not what its list says."""
        entry = next((one for one in listed if one["name"] == competition_id), None)
        if entry is None:
            raise MatchNotFoundError(f"There is no competition {competition_id}")
        its_own = hashlib.sha256(competition_id.encode("utf-8")).hexdigest()[:16]
        kept = self._cfg.cache_dir / f"{its_own}-{entry['sha256']}.jsonl.gz"
        with contextlib.suppress(FileNotFoundError):
            return kept.read_bytes()
        try:
            content = self._ask(entry["file"])
        except MatchSourceError as exc:
            before = self._version_before(its_own)
            if before is None:
                raise
            logger.warning("%s; the version before of %s is used", exc, competition_id)
            return before
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            return None
        if _keep(kept, content):
            for other in self._cfg.cache_dir.glob(f"{its_own}-*"):
                if other != kept:
                    with contextlib.suppress(OSError):  # somebody is reading it: it goes with the next version
                        other.unlink()
        return content

    def _version_before(self, its_own: str) -> bytes | None:
        for path in self._cfg.cache_dir.glob(f"{its_own}-*"):
            with contextlib.suppress(OSError):
                return path.read_bytes()
        return None

    def _recent(self, name: str, max_age_s: float) -> bytes:
        """A file that keeps its name when it changes: the one there is, unless it is old and there is another."""
        kept = self._cfg.cache_dir / name
        if kept.is_file() and time.time() - kept.stat().st_mtime < max_age_s:
            return kept.read_bytes()
        try:
            content = self._ask(name)
        except MatchSourceError as exc:
            if not kept.is_file():
                raise
            logger.warning("%s; the one of %s is used", exc, datetime.fromtimestamp(kept.stat().st_mtime))
            return kept.read_bytes()
        _keep(kept, content)
        return content

    def _ask(self, path: str) -> bytes:
        try:
            return self._read(path)
        except OSError as exc:
            raise MatchSourceError(f"The archive of matches cannot be read: {exc}") from exc


def _keep(path: Path, content: bytes) -> bool:
    """Whole or not at all: another request may be reading it, or writing the same. What was read serves even if it cannot be kept."""
    try:
        write_bytes_atomic(path, content)
    except OSError as exc:
        logger.warning("%s cannot be kept: %s", path.name, exc)
        return False
    return True


def _lines(content: bytes) -> Iterator[Document]:
    try:
        for line in gzip.decompress(content).decode("utf-8").split("\n"):
            if line.strip():
                yield json.loads(line)
    except (OSError, EOFError, zlib.error, ValueError) as exc:
        raise MatchSourceError(f"A file of the archive is damaged: {exc}") from exc


def _competition(entry: dict[str, Any], labels: dict[str, Any]) -> Competition:
    name, games = entry["name"], entry["games"]
    if "competition_label" in labels:
        return Competition(id=name, federation="feb", name=labels["competition_label"], season=labels["season_label"],
                           group=_once(labels["group_label"].replace('"', "")), games=games)
    parts = _FBCYL.match(name)
    if parts is None:  # a name of another kind can be chosen all the same
        return Competition(id=name, federation="fbcyl" if name.startswith("FBCYL_") else "feb", name=name.replace("_", " ").strip(),
                           season="", group="", games=games)
    year = int(parts["year"])
    return Competition(id=name, federation="fbcyl", name=parts["name"].replace("_", " "), season=f"{year}/{year + 1}",
                       group=parts["group"].replace("_", " "), games=games)


def _once(label: str) -> str:
    """The stages of a single round come twice: "7º-8º 7º-8º"."""
    words = label.split()
    half = len(words) // 2
    return " ".join(words[:half] if words and words[:half] == words[half:] else words)
