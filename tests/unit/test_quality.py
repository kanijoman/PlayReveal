"""What the report says of an analysis and when it is not good enough (playreveal/metrics/quality.py)."""

from __future__ import annotations

import pytest

from playreveal.config import Phase1Config
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from tests.tables import Row, rec, timeline

pytestmark = pytest.mark.unit


def _report(**fields: object) -> QualityReport:
    good = {
        "video_path": "test.mp4", "total_frames": 100, "avg_detections_per_frame": 5.0, "frames_below_min_players": 10,
        "track_id_switch_count": 2, "ball_visibility_ratio": 0.8, "avg_track_confidence": 0.75, "lost_track_ratio": 0.1,
    }
    return QualityReport.model_validate(good | fields)


class TestQualityReport:
    @pytest.mark.parametrize(("fields", "acceptable"), [
        ({}, True),
        ({"frames_below_min_players": 60}, False),  # more than three in ten
        ({"avg_track_confidence": 0.3}, False),
        ({"lost_track_ratio": 0.6}, False),
        ({"total_frames": 0, "frames_below_min_players": 0}, False),  # there is nothing to judge
    ])
    def test_it_is_acceptable_within_every_threshold(self, sample_config, fields: dict[str, object], acceptable: bool) -> None:
        assert _report(**fields).is_acceptable(sample_config) is acceptable

    def test_the_line_of_the_log_says_the_figures(self) -> None:
        assert "Ball visible: 80%" in _report().summary() and "ID switches: 2" in _report().summary()


def _analyze(seen: list[Row], total_frames: int, cfg: Phase1Config) -> QualityReport:
    return VideoQualityAnalyzer().analyze(timeline(seen, total_frames=total_frames), cfg)


class TestVideoQualityAnalyzer:
    def test_a_video_without_frames_has_nothing_to_say(self, sample_config) -> None:
        report = _analyze([], 0, sample_config)
        assert (report.total_frames, report.avg_track_confidence, report.track_id_switch_count) == (0, 0.0, 0)

    def test_enough_players_all_the_time_and_seen_clearly_are_acceptable(self, sample_config) -> None:
        report = _analyze([rec(track, frame) for frame in range(50) for track in range(3)], 50, sample_config)
        assert report.is_acceptable(sample_config) is True
        assert report.avg_track_confidence == pytest.approx(0.9, abs=1e-3)

    def test_a_track_missing_most_of_its_life_is_not_acceptable(self, sample_config) -> None:
        """Regression (#106): this used to pass for the wrong reason (one player per frame is low
        coverage) and TrackState.LOST was never produced. Lost is now the share of frames inside a
        track's life without a detection; coverage is kept fine here (3 continuous players)."""
        steady = [rec(track, frame) for frame in range(50) for track in range(3)]
        flicker = [rec(track, frame, confidence=0.85) for track in range(10, 20) for frame in (0, 49)]
        report = _analyze(steady + flicker, 50, sample_config)
        assert report.frames_below_min_players == 0
        assert report.is_acceptable(sample_config) is False


class TestThoseOutOfTheCourt:
    """DETECT-01: the bench and the public come and go all the time, and say nothing of how well the players are followed."""

    @staticmethod
    def _outside(track: int, frame: int) -> Row:
        return rec(track, frame, (-2.0, 20.0), is_in_court=False)

    def test_they_are_not_among_the_players_of_a_frame(self, sample_config) -> None:
        seen = [row for frame in range(10) for row in (rec(1, frame), self._outside(2, frame))]
        assert _analyze(seen, 10, sample_config).avg_detections_per_frame == 1.0

    def test_nor_do_their_numbers_count_as_switches(self, sample_config) -> None:
        seen = [rec(1, 0), self._outside(2, 0), rec(1, 1), self._outside(3, 1)]
        assert _analyze(seen, 2, sample_config).track_id_switch_count == 0


class TestIdSwitches:
    @pytest.mark.parametrize(("by_frame", "switches"), [
        ([{1, 2}, {1, 2}], 0),
        ([{1, 2}, {1, 3}], 1),
        ([{1, 2}, {3, 4}], 2),
        ([{1, 2}, {1, 2, 3}], 0),  # someone comes in
        ([{1, 2, 3}, {1, 2}], 0),  # someone leaves
        ([{1, 2}, set(), {1, 3}], 1),  # from a frame to the next one with somebody
        ([{1}, {2}, {1}, {1}], 2),
        ([set(), {1, 2, 3}], 0),
    ])
    def test_they_are_those_who_appear_when_others_disappear(self, sample_config, by_frame: list[set[int]], switches: int) -> None:
        seen = [rec(track, frame) for frame, tracks in enumerate(by_frame) for track in tracks]
        assert _analyze(seen, len(by_frame), sample_config).track_id_switch_count == switches
