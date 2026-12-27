"""Quality report over the whole video, not only over the frames that have detections (#106)."""

from __future__ import annotations

import pytest

from playreveal.config import Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.export.models import Replay
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from tests.unit.test_quality import _make_enriched, _make_timeline

pytestmark = pytest.mark.unit

CFG = Phase1Config()


def _players(frames: range, tracks: int = 3) -> list:
    return [_make_enriched(track_id=t, frame_idx=f, confidence=0.9) for f in frames for t in range(tracks)]


def _ball(frames: range, **kw) -> list:
    return [_make_enriched(track_id=-1, frame_idx=f, detection_class=DetectionClass.BALL, **kw) for f in frames]


def _analyze(records: list, total: int, cfg: Phase1Config = CFG):
    return VideoQualityAnalyzer().analyze(_make_timeline(records, total_frames=total), cfg)


class TestCoverageIsOverTotalFrames:
    def test_detections_in_one_percent_of_the_frames_are_not_acceptable_regression(self) -> None:
        """Symptom: 1000 frames with players in only 10 → frames_below_min_players = 0 and acceptable."""
        report = _analyze(_players(range(10)), total=1000)
        assert report.frames_below_min_players == 990
        assert report.avg_detections_per_frame == pytest.approx(30 / 1000)
        assert report.is_acceptable(CFG) is False

    def test_ball_visibility_is_over_total_frames_regression(self) -> None:
        """Symptom: a ball seen in 10 of 100 frames, with people only there, gave 0.91 or 1.0."""
        report = _analyze(_players(range(100)) + _ball(range(10)), total=100)
        assert report.ball_visibility_ratio == pytest.approx(0.10)

    @pytest.mark.parametrize(
        ("records", "total", "below", "avg", "ball"),
        [
            ([], 50, 50, 0.0, 0.0),                       # nothing detected
            (_players(range(1)), 1, 0, 3.0, 0.0),         # a single frame, no ball
            (_players(range(1), tracks=1), 1, 1, 1.0, 0.0),  # a single frame below the minimum
            (_players(range(4)), 4, 0, 3.0, 0.0),         # no ball at all
            (_players(range(4)) + _ball(range(4)), 4, 0, 3.0, 1.0),
        ],
    )
    def test_edge_cases(self, records: list, total: int, below: int, avg: float, ball: float) -> None:
        report = _analyze(records, total)
        assert (report.frames_below_min_players, report.avg_detections_per_frame, report.ball_visibility_ratio) == (
            below, pytest.approx(avg), pytest.approx(ball),
        )


class TestReplaysAreNotJudged:
    """They are not play to see (#19): what was detected in them says nothing of the analysis, for better or worse."""

    @staticmethod
    def _analyze(records: list, total: int, *replays: range) -> QualityReport:
        found = [Replay(first_frame_idx=r.start, last_frame_idx=r.stop - 1, start_ms=0.0, end_ms=0.0) for r in replays]
        timeline = _make_timeline(records, total_frames=total).model_copy(update={"replays": found})
        return VideoQualityAnalyzer().analyze(timeline, CFG)

    def test_the_report_is_that_of_the_live_play_and_says_how_much_was_left_out(self) -> None:
        live = _players(range(40)) + _ball(range(20)) + _players(range(60, 100))
        replay = _players(range(40, 50), tracks=1) + _ball(range(40, 60)) + [_make_enriched(track_id=9, frame_idx=45, confidence=0.1)]
        report = self._analyze(live + replay, 100, range(40, 60))
        alone = _analyze(_players(range(80)) + _ball(range(20)), total=80)
        for judged in ("avg_detections_per_frame", "frames_below_min_players", "ball_visibility_ratio",
                       "avg_track_confidence", "lost_track_ratio", "track_id_switch_count"):
            assert getattr(report, judged) == pytest.approx(getattr(alone, judged)), judged
        assert (report.total_frames, report.live_frames, report.replay_count, report.replay_seconds) == (100, 80, 1, 0.8)

    def test_too_few_players_are_too_few_of_the_live_frames_regression(self) -> None:
        """30 frames without players are half of 60, but only a third of a video with 30 more of replays."""
        report = self._analyze(_players(range(30)), 90, range(60, 75), range(75, 90))
        assert report.frames_below_min_players == 30 and report.live_frames == 60
        assert report.is_acceptable(Phase1Config(quality_max_low_coverage_ratio=0.4)) is False

    def test_a_video_that_is_all_replay_has_nothing_to_judge(self) -> None:
        report = self._analyze(_players(range(10)), 10, range(10))
        assert (report.avg_detections_per_frame, report.ball_visibility_ratio, report.is_acceptable(CFG)) == (0.0, 0.0, False)


class TestLostTrackRatio:
    def test_it_measures_the_frames_a_track_is_missing_inside_its_life_regression(self) -> None:
        """Symptom: nobody produced TrackState.LOST, so the web always showed «perdidos 0,0 %»."""
        # One track alive over frames 0-29 but detected only on 0-9 and 20-29: 10 of 30 frames lost.
        report = _analyze(_players(range(10), tracks=1) + _players(range(20, 30), tracks=1), total=30)
        assert report.lost_track_ratio == pytest.approx(10 / 30)

    def test_continuous_tracks_lose_nothing(self) -> None:
        assert _analyze(_players(range(50)), total=50).lost_track_ratio == 0.0

    def test_many_flickering_tracks_make_the_video_unacceptable_and_the_thresholds_come_from_config(self) -> None:
        flickering = [r for t in range(10, 20) for r in (
            _make_enriched(track_id=t, frame_idx=0), _make_enriched(track_id=t, frame_idx=49))]
        records = _players(range(50)) + flickering
        report = _analyze(records, total=50)
        assert report.lost_track_ratio > 0.5
        assert report.is_acceptable(CFG) is False
        assert report.is_acceptable(Phase1Config(quality_max_lost_ratio=0.95)) is True
