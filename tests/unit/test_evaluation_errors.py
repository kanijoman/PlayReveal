"""One readable line per problem of the bench files (playreveal/evaluation/errors.py)."""

from __future__ import annotations

import errno
from pathlib import Path

import pytest
from pydantic import ValidationError

from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.errors import describe_error

pytestmark = pytest.mark.unit


def test_a_file_that_cannot_be_read_is_named_without_its_directory(tmp_path: Path) -> None:
    """Review of #142: the report lists unreadable clips; a path in it would leak the user's folders."""
    error = FileNotFoundError(errno.ENOENT, "annotation not found", str(tmp_path / "g1-c1" / "tracks.txt"))
    assert describe_error(error) == "annotation not found: tracks.txt"


def test_an_oserror_without_a_file_is_its_plain_message() -> None:
    assert describe_error(PermissionError("denied")) == "denied"


def test_a_validation_error_is_one_line_with_the_field() -> None:
    with pytest.raises(ValidationError) as raised:
        AnnotatedBox(frame=0, track_id=1, x=0, y=0, w=1, h=1, cls=TrackClass.PLAYER)
    line = describe_error(raised.value)
    assert "\n" not in line and line.startswith("frame")
