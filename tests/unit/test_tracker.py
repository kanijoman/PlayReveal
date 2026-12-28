"""Who is who from frame to frame (playreveal/tracking/tracker.py), with the real ByteTrack."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest

from playreveal.config import Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.tables import BOX, TRACKS
from playreveal.tracking.models import BALL_TRACK_ID, TrackState
from playreveal.tracking.tracker import TrackerConfig, follow_everyone
from tests.tables import Row, detections, found, rows

pytestmark = pytest.mark.unit

_BALL = DetectionClass.BALL


def _followed(seen: Iterable[Row], frames: int, config: TrackerConfig = TrackerConfig()) -> list[SimpleNamespace]:
    """In a broadcast of 25 frames a second whose first one lasts longer than the rest."""
    return rows(follow_everyone(detections(seen), 389.0 + 40.0 * np.arange(frames), config))


class TestPeople:
    def test_each_one_keeps_a_number_of_their_own(self) -> None:
        seen = [found(f, x + 5 * f) for f in range(10) for x in (100, 400, 900)]
        followed = _followed(seen, 10)
        assert [{key: getattr(r, key) for key in ("frame_idx", *BOX)} for r in followed] == [
            {key: row[key] for key in ("frame_idx", *BOX)} for row in seen]
        assert len({(r.track_id, r.x_min - 5 * r.frame_idx) for r in followed}) == len({r.track_id for r in followed}) == 3
        assert all(r.timestamp_ms == 389.0 + 40.0 * r.frame_idx and r.confidence == pytest.approx(0.9) for r in followed)

    def test_they_are_confirmed_when_they_have_been_seen_enough_times(self) -> None:
        followed = _followed([found(f, 100) for f in (0, 1, 3, 4)], 5, TrackerConfig(min_hits=3))
        assert [r.track_state for r in followed] == [TrackState.TENTATIVE] * 2 + [TrackState.CONFIRMED] * 2

    def test_someone_is_what_they_were_taken_for_the_first_time(self) -> None:
        """Nobody goes from player to referee in the middle of a match: it is the detector that changes its mind."""
        followed = _followed([found(f, 100, what=DetectionClass.REFEREE if f else DetectionClass.PLAYER) for f in range(5)], 5)
        assert len({r.track_id for r in followed}) == 1 and {r.detection_class for r in followed} == {DetectionClass.PLAYER}

    @pytest.mark.parametrize(("fps", "unseen", "people"), [(25.0, 5, 1), (25.0, 7, 2), (50.0, 7, 1), (50.0, 12, 2)])
    def test_who_is_not_seen_for_too_long_comes_back_as_someone_else(self, fps: float, unseen: int, people: int) -> None:
        """The frames that nobody is seen in go by too, with a ball in them or not, and count for what they last: ByteTrack
        always took them for those of a video of 25 a second (#23)."""
        back = 10 + unseen
        seen = [found(f, 100) for f in (*range(10), *range(back, back + 10))]
        config = TrackerConfig(max_age=6, frame_rate=fps)
        for balls in ([], [found(f, 600, what=_BALL) for f in range(back + 10)]):
            followed = [r for r in _followed([*seen, *balls], back + 10, config) if r.track_id != BALL_TRACK_ID]
            assert len({r.track_id for r in followed}) == people

    @pytest.mark.parametrize("frames", [0, 5])
    def test_a_video_in_which_nobody_is_seen(self, frames: int) -> None:
        followed = follow_everyone(detections([]), np.arange(frames) * 40.0, TrackerConfig())
        assert followed.is_empty() and followed.schema == TRACKS

    def test_each_video_begins_from_the_first_number(self) -> None:
        seen = [found(f, 100) for f in range(5)]
        assert _followed(seen, 5) == _followed(seen, 5)

    def test_it_says_how_far_it_has_got(self) -> None:
        said: list[tuple[int, int]] = []
        follow_everyone(detections([]), np.arange(3) * 40.0, TrackerConfig(), lambda *at: said.append(at))
        assert said == [(1, 3), (2, 3), (3, 3)]


class TestConfidence:
    """#96. `tracker_iou_threshold` was given to ByteTrack as its `minimum_matching_threshold`, which is a maximum *cost* on
    `1 - IoU * confidence` and not a minimum IoU: a still box below 0.6 or so of confidence never went on."""

    @pytest.mark.parametrize("confidence", [0.45, 0.50, 0.58, 0.62, 0.95])
    def test_a_still_box_keeps_its_number_regression(self, confidence: float) -> None:
        """Symptom: ids 1, -, 2, -, 3... (or none at all) for a motionless box at 0.45-0.62 confidence."""
        followed = _followed([found(f, 100, confidence=confidence) for f in range(12)], 12)
        assert [r.frame_idx for r in followed] == list(range(12)) and len({r.track_id for r in followed}) == 1

    @pytest.mark.parametrize(("below", "begins"), [(0.0, True), (0.02, False)])
    def test_someone_begins_to_be_followed_from_the_confidence_that_is_set(self, below: float, begins: bool) -> None:
        """That of the detector: ByteTrack asked for 0.1 more."""
        cfg = Phase1Config()
        assert cfg.confidence_threshold == cfg.track_activation_threshold
        config = TrackerConfig(track_activation_threshold=cfg.track_activation_threshold)
        assert bool(_followed([found(0, 100, confidence=cfg.confidence_threshold - below)], 1, config)) is begins

    def test_the_matching_threshold_is_a_cost_not_an_iou(self) -> None:
        """Below 0.5 it rejects any pair under 0.5 confidence: it must stay permissive."""
        assert TrackerConfig().matching_threshold == Phase1Config().tracker_matching_threshold >= 0.7


class TestTheBall:
    def test_it_is_the_best_one_of_each_frame_and_is_not_followed(self) -> None:
        """It is a single one, seen for moments: whoever sees it, it is there (#97: it was twice in the same frame)."""
        balls = [found(f, x, what=_BALL, confidence=sure) for f in (1, 3) for x, sure in ((10, 0.3), (600, 0.6), (700, 0.5))]
        people = [found(f, 100) for f in range(5)]
        followed = _followed([*balls, *people], 5)
        assert [(r.frame_idx, r.track_id == BALL_TRACK_ID) for r in followed] == [
            (0, False), (1, False), (1, True), (2, False), (3, False), (3, True), (4, False)]
        for seen in (r for r in followed if r.track_id == BALL_TRACK_ID):
            assert (seen.x_min, seen.detection_class, seen.track_state) == (600.0, _BALL, TrackState.CONFIRMED)

    def test_the_first_one_if_two_are_as_good(self) -> None:
        [ball] = _followed([found(0, x, what=_BALL, confidence=0.5) for x in (600, 10)], 1)
        assert ball.x_min == 600.0
