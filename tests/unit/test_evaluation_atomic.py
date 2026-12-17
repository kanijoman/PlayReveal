"""Crash-safe writes of the bench files (playreveal/evaluation/atomic.py, #127)."""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.evaluation.atomic import write_files_atomic, write_text_atomic

pytestmark = pytest.mark.unit

_UNENCODABLE = "\ud800"  # a lone surrogate: str, but not UTF-8


def test_writes_utf8_with_unix_newlines_and_creates_the_directory(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "a.json"
    write_text_atomic(target, "Č\n")
    assert target.read_bytes() == "Č\n".encode()


def test_replaces_the_previous_content_and_leaves_no_temporaries(tmp_path: Path) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("old a", encoding="utf-8")
    write_files_atomic({a: "new a", b: "new b"})
    assert (a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")) == ("new a", "new b")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "b.txt"]


def test_a_failure_while_writing_leaves_every_target_untouched(tmp_path: Path) -> None:
    """Regression: tracks.txt was rewritten before tracks.json failed, and the ids no longer agreed."""
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("old a", encoding="utf-8")
    b.write_text("old b", encoding="utf-8")
    with pytest.raises(UnicodeEncodeError):
        write_files_atomic({a: "new a", b: _UNENCODABLE})
    assert (a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")) == ("old a", "old b")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "b.txt"]


def test_a_failure_does_not_create_the_files_that_did_not_exist(tmp_path: Path) -> None:
    a = tmp_path / "a.txt"
    with pytest.raises(UnicodeEncodeError):
        write_text_atomic(a, _UNENCODABLE)
    assert list(tmp_path.iterdir()) == []
