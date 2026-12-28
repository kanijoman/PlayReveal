"""From who was seen in a video to its timeline (playreveal/pipeline/timeline.py)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest

from playreveal.config import Phase1Config
from playreveal.court.coordinates import still_court
from playreveal.court.models import HomographyMatrix
from playreveal.export.models import GameTimeline, Replay
from playreveal.pipeline.timeline import timeline_of
from playreveal.tables import PROXIMITY, RECORDS
from tests.tables import Row, rec, tracks

pytestmark = pytest.mark.unit

_FRAMES, _REPLAY = 100, range(60, 100)
_COURT = still_court(HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0])), _FRAMES)  # ten pixels a metre


def _at(track: int, frame: int, x_m: float) -> Row:
    return rec(track, frame, None, box=(10 * x_m - 2, 51, 10 * x_m + 2, 60))


def _timeline(seen: Iterable[Row]) -> GameTimeline:
    instants = 40.0 * np.arange(_FRAMES) + 7
    return timeline_of(Path("match.mp4"), 25.0, tracks(seen), instants, _COURT.without([_REPLAY]), [_REPLAY], Phase1Config())


def test_it_says_what_was_processed_and_when_its_replays_are_on_air() -> None:
    """Even if nobody was seen in it."""
    found = _timeline([])
    assert (found.video_path, found.fps, found.total_frames) == ("match.mp4", 25.0, 100)
    assert found.replays == [Replay(first_frame_idx=60, last_frame_idx=99, start_ms=2407.0, end_ms=3967.0)]
    assert (found.records.schema, found.proximity.schema) == (RECORDS, PROXIMITY)


def test_who_is_close_to_whom_is_of_those_who_are_left() -> None:
    """Those of the bench are close to each other too, and someone seen for a moment to both players. In a replay nobody is
    anywhere."""
    seen = [row for n in range(_FRAMES) for row in (
        _at(1, n, 5.0), _at(2, n, 6.0), *([_at(3, n, 5.5)] if n < 5 else []), _at(4, n, -5.0), _at(5, n, -5.5))]
    found = _timeline(seen)
    assert (found.records.schema, set(found.records["track_id"])) == (RECORDS, {1, 2})
    assert found.proximity.select("track_id_a", "track_id_b", "frame_idx").rows() == [(1, 2, n) for n in range(_REPLAY.start)]
