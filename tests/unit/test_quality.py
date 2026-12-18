"""Unit tests for QualityReport and VideoQualityAnalyzer."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from playreveal.court.models import CourtPoint
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.export.models import EnrichedTrackRecord, GameTimeline
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.tracking.models import TrackState

pytestmark = pytest.mark.unit


_BBOX = BoundingBox(x_min=0.0, y_min=0.0, x_max=60.0, y_max=120.0)
_COURT = CourtPoint(x_m=5.0, y_m=5.0)


def _make_enriched(
    track_id: int = 1,
    frame_idx: int = 0,
    ts_ms: float = 0.0,
    confidence: float = 0.85,
    track_state: TrackState = TrackState.CONFIRMED,
    detection_class: DetectionClass = DetectionClass.PLAYER,
) -> EnrichedTrackRecord:
    return EnrichedTrackRecord(
        track_id=track_id,
        frame_idx=frame_idx,
        timestamp_ms=ts_ms,
        bbox=_BBOX,
        court_pos=_COURT,
        confidence=confidence,
        track_state=track_state,
        detection_class=detection_class,
        velocity_ms=0.0,
        acceleration_ms2=0.0,
        heading_deg=0.0,
        is_stationary=True,
    )


def _make_timeline(
    records: list[EnrichedTrackRecord],
    total_frames: int = 50,
) -> GameTimeline:
    return GameTimeline(
        video_path="test.mp4",
        processed_at=datetime.now(UTC),
        fps=25.0,
        total_frames=total_frames,
        records=records,
        proximity_records=[],
    )


class TestQualityReport:
    def test_acceptable_report(self, sample_config) -> None:
        report = QualityReport(
            video_path="test.mp4",
            total_frames=100,
            avg_detections_per_frame=5.0,
            frames_below_min_players=10,  # 10% < 30%
            track_id_switch_count=2,
            ball_visibility_ratio=0.8,
            avg_track_confidence=0.75,
            lost_track_ratio=0.1,
        )
        assert report.is_acceptable(sample_config) is True

    def test_unacceptable_low_coverage(self, sample_config) -> None:
        report = QualityReport(
            video_path="test.mp4",
            total_frames=100,
            avg_detections_per_frame=2.0,
            frames_below_min_players=60,  # 60% > 30% threshold
            track_id_switch_count=0,
            ball_visibility_ratio=0.5,
            avg_track_confidence=0.75,
            lost_track_ratio=0.1,
        )
        assert report.is_acceptable(sample_config) is False

    def test_unacceptable_low_confidence(self, sample_config) -> None:
        report = QualityReport(
            video_path="test.mp4",
            total_frames=100,
            avg_detections_per_frame=5.0,
            frames_below_min_players=5,
            track_id_switch_count=0,
            ball_visibility_ratio=0.8,
            avg_track_confidence=0.30,  # below 0.4 threshold
            lost_track_ratio=0.1,
        )
        assert report.is_acceptable(sample_config) is False

    def test_summary_is_non_empty_string(self, sample_config) -> None:
        report = QualityReport(
            video_path="test.mp4",
            total_frames=50,
            avg_detections_per_frame=5.0,
            frames_below_min_players=2,
            track_id_switch_count=0,
            ball_visibility_ratio=0.9,
            avg_track_confidence=0.7,
            lost_track_ratio=0.05,
        )
        assert isinstance(report.summary(), str)
        assert len(report.summary()) > 0


class TestVideoQualityAnalyzer:
    def test_analyze_empty_timeline(self, sample_config) -> None:
        timeline = _make_timeline(records=[], total_frames=0)
        analyzer = VideoQualityAnalyzer()
        report = analyzer.analyze(timeline, sample_config)
        assert report.total_frames == 0
        assert report.avg_track_confidence == pytest.approx(0.0)

    def test_analyze_all_confirmed_high_confidence(self, sample_config) -> None:
        # 3 player records per frame to satisfy min_players_per_frame=3
        records = [
            _make_enriched(track_id=t, frame_idx=i, confidence=0.9)
            for i in range(50)
            for t in range(3)
        ]
        timeline = _make_timeline(records=records, total_frames=50)
        analyzer = VideoQualityAnalyzer()
        report = analyzer.analyze(timeline, sample_config)
        assert report.is_acceptable(sample_config) is True
        assert report.avg_track_confidence == pytest.approx(0.9, abs=1e-3)

    def test_a_track_missing_most_of_its_life_is_not_acceptable(self, sample_config) -> None:
        """Regression (#106): this used to pass for the wrong reason (one player per frame is low
        coverage) and TrackState.LOST was never produced. Lost is now the share of frames inside a
        track's life without a detection; coverage is kept fine here (3 continuous players)."""
        steady = [_make_enriched(track_id=t, frame_idx=i, confidence=0.9) for i in range(50) for t in range(3)]
        flicker = [_make_enriched(track_id=t, frame_idx=f) for t in range(10, 20) for f in (0, 49)]
        report = VideoQualityAnalyzer().analyze(_make_timeline(steady + flicker, total_frames=50), sample_config)
        assert report.frames_below_min_players == 0
        assert report.is_acceptable(sample_config) is False
