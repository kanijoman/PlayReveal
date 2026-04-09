"""Unit tests for detection domain models."""

from __future__ import annotations

import pytest

from playreveal.detection.models import (
    BoundingBox,
    Detection,
    DetectionBatch,
    DetectionClass,
)

pytestmark = pytest.mark.unit


class TestBoundingBox:
    def test_center(self) -> None:
        bbox = BoundingBox(x_min=0.0, y_min=0.0, x_max=100.0, y_max=80.0)
        assert bbox.center == (50.0, 40.0)

    def test_area(self) -> None:
        bbox = BoundingBox(x_min=10.0, y_min=20.0, x_max=60.0, y_max=70.0)
        assert bbox.area == pytest.approx(2500.0)

    def test_width_height(self) -> None:
        bbox = BoundingBox(x_min=10.0, y_min=5.0, x_max=70.0, y_max=125.0)
        assert bbox.width == pytest.approx(60.0)
        assert bbox.height == pytest.approx(120.0)

    def test_foot_point_is_bottom_center(self) -> None:
        bbox = BoundingBox(x_min=0.0, y_min=0.0, x_max=60.0, y_max=120.0)
        fx, fy = bbox.foot_point()
        assert fx == pytest.approx(30.0)
        assert fy == pytest.approx(120.0)

    def test_scale_multiplies_coords(self) -> None:
        bbox = BoundingBox(x_min=10.0, y_min=20.0, x_max=50.0, y_max=80.0)
        scaled = bbox.scale(2.0, 3.0)
        assert scaled.x_min == pytest.approx(20.0)
        assert scaled.y_min == pytest.approx(60.0)
        assert scaled.x_max == pytest.approx(100.0)
        assert scaled.y_max == pytest.approx(240.0)

    def test_invalid_bbox_raises(self) -> None:
        with pytest.raises(Exception):
            BoundingBox(x_min=100.0, y_min=0.0, x_max=50.0, y_max=80.0)


class TestDetectionBatch:
    def test_players_filters_correct_class(self, sample_detection_batch) -> None:
        players = sample_detection_batch.players()
        assert all(d.detection_class == DetectionClass.PLAYER for d in players)
        assert len(players) == 5

    def test_ball_returns_single_ball(self, sample_detection_batch) -> None:
        ball = sample_detection_batch.ball()
        assert ball is not None
        assert ball.detection_class == DetectionClass.BALL

    def test_ball_returns_none_when_absent(self) -> None:
        batch = DetectionBatch(
            detections=[
                Detection(
                    bbox=BoundingBox(x_min=0.0, y_min=0.0, x_max=60.0, y_max=120.0),
                    detection_class=DetectionClass.PLAYER,
                    confidence=0.9,
                    frame_idx=0,
                    timestamp_ms=0.0,
                )
            ],
            frame_idx=0,
            timestamp_ms=0.0,
        )
        assert batch.ball() is None

    def test_empty_batch(self) -> None:
        batch = DetectionBatch(detections=[], frame_idx=0, timestamp_ms=0.0)
        assert batch.players() == []
        assert batch.ball() is None
