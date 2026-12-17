"""Crash-safe writes of the bench files (playreveal/evaluation/atomic.py, #127)."""

from __future__ import annotations

import os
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


class TestAFailureWhilePublishing:
    """The temporaries are all written first, but the replacements go one after another (review of #142)."""

    @staticmethod
    def _lock(monkeypatch: pytest.MonkeyPatch, locked: Path, *, also_after_first_use: Path | None = None) -> None:
        """`os.replace` fails onto *locked* (a file another program holds open) and, if given, onto the
        other path from its second use on (the one that would put the first file back)."""
        real, uses = os.replace, {"n": 0}

        def replace(src: Path, dst: Path) -> None:
            if Path(dst) == locked:
                raise PermissionError(13, "locked", str(dst))
            if also_after_first_use is not None and Path(dst) == also_after_first_use:
                uses["n"] += 1
                if uses["n"] > 1:
                    raise PermissionError(13, "locked too", str(dst))
            real(src, dst)

        monkeypatch.setattr(os, "replace", replace)

    def test_a_failed_replacement_puts_back_the_files_already_replaced(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: tracks.txt was published, tracks.json failed, and the ids no longer agreed."""
        a, b = tmp_path / "tracks.txt", tmp_path / "tracks.json"
        a.write_text("old a", encoding="utf-8")
        b.write_text("old b", encoding="utf-8")
        self._lock(monkeypatch, b)
        with pytest.raises(PermissionError):
            write_files_atomic({a: "new a", b: "new b"})
        assert (a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")) == ("old a", "old b")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["tracks.json", "tracks.txt"]

    def test_a_file_that_did_not_exist_is_removed_again(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        b.write_text("old b", encoding="utf-8")
        self._lock(monkeypatch, b)
        with pytest.raises(PermissionError):
            write_files_atomic({a: "new a", b: "new b"})
        assert not a.exists() and b.read_text(encoding="utf-8") == "old b"

    def test_a_file_that_cannot_be_put_back_is_named_in_the_error(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("old a", encoding="utf-8")
        b.write_text("old b", encoding="utf-8")
        self._lock(monkeypatch, b, also_after_first_use=a)
        with pytest.raises(PermissionError) as raised:
            write_files_atomic({a: "new a", b: "new b"})
        assert any("a.txt" in note for note in raised.value.__notes__)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["a.txt", "b.txt"]  # no temporary left behind
