"""From who was seen in a video to its timeline (playreveal/pipeline/timeline.py)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from playreveal.config import Phase1Config
from playreveal.court.coordinates import VideoCourt
from playreveal.detection.models import DetectionClass
from playreveal.pipeline.timeline import timeline_of
from playreveal.tracking.models import BALL_TRACK_ID
from tests.unit.test_signals_enrichment import FPS, _frame, _seen

pytestmark = pytest.mark.unit

_LIVE, _REPLAY = range(100), range(100, 400)


@pytest.mark.parametrize(("track", "what"), [(7, DetectionClass.PLAYER), (BALL_TRACK_ID, DetectionClass.BALL)])
@pytest.mark.parametrize(("live", "again", "left"), [
    (4, 219, (0, 219)),  # someone in adareva-sevilla-1
    (5, 5, (0, 0)),
    (67, 6, (67, 0)),
    (10, 10, (10, 10)),
])
def test_a_replay_does_not_make_a_short_track_longer_regression(
    track: int, what: DetectionClass, live: int, again: int, left: tuple[int, int]
) -> None:
    """Symptom (#19): what is seen for fewer frames than anybody is stayed in the live play, and counted, if the same
    number went on in the replay that came next. That of the ball always does."""
    there = range(_REPLAY.start - live, _REPLAY.start + again)
    seen = deque(_frame(n, *([_seen(track, n, 5.0, 6.0, what)] if n in there else [])) for n in range(_REPLAY.stop))
    video = SimpleNamespace(effective_fps=FPS, frames_delivered=_REPLAY.stop)
    records = timeline_of(Path("match.mp4"), video, seen, VideoCourt({}), [_REPLAY], Phase1Config()).records
    assert (sum(r.frame_idx in _LIVE for r in records), sum(r.frame_idx in _REPLAY for r in records)) == left
