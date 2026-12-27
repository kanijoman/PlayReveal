"""Foot projection keeps its sub-pixel precision and happens once per frame (#111)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from playreveal.court.coordinates import CourtCoordinateTransformer, VideoCourt
from playreveal.court.models import CourtPoint, HomographyMatrix
from playreveal.detection.models import BoundingBox, DetectionClass
from playreveal.signals.proximity import proximity_pairs
from playreveal.tracking.models import TrackFrame, TrackSnapshot, TrackState

pytestmark = pytest.mark.unit

FPS = 25.0


def _camera() -> tuple[CourtCoordinateTransformer, np.ndarray]:
    """A 1080p broadcast-like view: pixel → court homography and its inverse (court → pixel)."""
    pixels = np.float32([[560, 200], [1360, 200], [1820, 1000], [100, 1000]])
    court = np.float32([[0, 15], [28, 15], [28, 0], [0, 0]])
    matrix = cv2.getPerspectiveTransform(pixels, court).astype(np.float64)
    return CourtCoordinateTransformer(HomographyMatrix(matrix=matrix)), np.linalg.inv(matrix)


def _snapshot(track_id: int, foot_x: float, foot_y: float, state: TrackState = TrackState.CONFIRMED) -> TrackSnapshot:
    return TrackSnapshot(
        track_id=track_id, detection_class=DetectionClass.PLAYER, state=state,
        bbox=BoundingBox(x_min=foot_x - 30, y_min=foot_y - 120, x_max=foot_x + 30, y_max=foot_y),
        confidence=0.9, frame_idx=0, timestamp_ms=0.0,
    )


def _to_pixel(inverse: np.ndarray, x_m: float, y_m: float) -> tuple[float, float]:
    px, py, w = inverse @ np.array([x_m, y_m, 1.0])
    return float(px / w), float(py / w)


class TestSubPixelProjection:
    def test_a_foot_between_pixels_is_not_rounded_regression(self) -> None:
        """Symptom: the foot point was cut to an integer pixel before the homography."""
        transformer = CourtCoordinateTransformer(HomographyMatrix(matrix=np.diag([0.01, 0.01, 1.0])))
        court = transformer.track_to_court(_snapshot(1, 100.5, 200.5))
        assert (court.x_m, court.y_m) == (pytest.approx(1.005, abs=1e-9), pytest.approx(2.005, abs=1e-9))

    def test_a_two_metre_walk_far_from_the_camera_measures_two_metres_regression(self) -> None:
        """Symptom: a 2.00 m diagonal walk at 1 m/s measured 2.22 m and its speed jumped 0.39-2.00 m/s."""
        transformer, inverse = _camera()
        steps = 50
        positions = [(10.0 + 1.4142 * i / steps, 13.0 + 1.4142 * i / steps) for i in range(steps + 1)]
        courts = [transformer.track_to_court(_snapshot(1, *_to_pixel(inverse, x, y))) for x, y in positions]
        walked = [math.dist((a.x_m, a.y_m), (b.x_m, b.y_m)) for a, b in zip(courts, courts[1:], strict=False)]
        assert sum(walked) == pytest.approx(2.0, rel=0.01)
        assert (max(walked) - min(walked)) * FPS < 0.05  # m/s

    def test_batch_projection_matches_the_single_one(self) -> None:
        transformer, inverse = _camera()
        snaps = [_snapshot(i, *_to_pixel(inverse, 5.0 + i, 3.0 + 0.5 * i)) for i in range(4)]
        batch = transformer.tracks_to_court(snaps)
        assert list(batch) == [0, 1, 2, 3]
        for snap in snaps:
            single = transformer.track_to_court(snap)
            assert (batch[snap.track_id].x_m, batch[snap.track_id].y_m) == pytest.approx((single.x_m, single.y_m))

    def test_no_snapshots_project_to_nothing(self) -> None:
        assert _camera()[0].tracks_to_court([]) == {}

    def test_a_box_projects_without_building_a_snapshot(self) -> None:
        transformer, inverse = _camera()
        snap = _snapshot(1, *_to_pixel(inverse, 12.0, 6.0))
        assert transformer.bbox_to_court(snap.bbox) == transformer.track_to_court(snap)


class TestStretches:
    """Within a stretch, a frame follows the one before: the same shot, and the court is known in both (#20)."""

    @pytest.mark.parametrize(("frames", "cuts", "stretches"), [
        (range(5), (), [range(0, 5)]),
        ((), (), []),
        ((3,), (), [range(3, 4)]),
        ((0, 1, 5, 6, 7), (), [range(0, 2), range(5, 8)]),
        (range(6), (4,), [range(0, 4), range(4, 6)]),
        (range(6), (0,), [range(0, 6)]),
        ((0, 1, 4, 5), (3,), [range(0, 2), range(4, 6)]),  # a cut nobody saw the court in changes nothing
        (range(6), (2, 3), [range(0, 2), range(2, 3), range(3, 6)]),
    ])
    def test_they_end_where_the_court_is_lost_and_at_the_cuts(
        self, frames: range | tuple[int, ...], cuts: tuple[int, ...], stretches: list[range]
    ) -> None:
        assert VideoCourt(dict.fromkeys(frames, _camera()[0]), frozenset(cuts)).stretches == stretches

    def test_a_replay_has_no_court_and_nobody_is_followed_across_it(self) -> None:
        """What it shows has already been counted (#19), and whoever comes after it was not there when it began."""
        court = VideoCourt(dict.fromkeys(range(10), _camera()[0]), frozenset({3, 7}))
        live = court.without([range(3, 7)])
        assert list(live.frames) == [0, 1, 2, 7, 8, 9] and live.stretches == [range(0, 3), range(7, 10)]
        assert live.cuts == court.cuts and len(court.frames) == 10 and court.without([]).stretches == court.stretches


class TestProximityUsesProjectedPositions:
    @staticmethod
    def _frame(*ids: int, state: TrackState = TrackState.CONFIRMED) -> TrackFrame:
        return TrackFrame(snapshots=[_snapshot(i, 100.0, 200.0, state) for i in ids], frame_idx=3, timestamp_ms=120.0)

    def test_pairs_come_from_the_positions_given_not_from_a_new_projection(self) -> None:
        positions = {1: CourtPoint(x_m=5.0, y_m=5.0), 2: CourtPoint(x_m=6.0, y_m=5.0), 3: CourtPoint(x_m=20.0, y_m=5.0)}
        pairs = proximity_pairs(self._frame(1, 2, 3), positions, max_distance_m=4.0)
        assert [(p.track_id_a, p.track_id_b, p.frame_idx, p.timestamp_ms, p.distance_m) for p in pairs] == [
            (1, 2, 3, 120.0, pytest.approx(1.0))]

    def test_two_are_the_same_pair_whichever_is_seen_first_regression(self) -> None:
        """Symptom (#210): the order in a frame changes from one to the next, so the report had (3, 7) and (7, 3) as two
        pairs, and half of its rows were pieces of the same moments."""
        positions = {3: CourtPoint(x_m=5.0, y_m=5.0), 7: CourtPoint(x_m=6.0, y_m=5.0)}
        for order in ((3, 7), (7, 3)):
            [pair] = proximity_pairs(self._frame(*order), positions, max_distance_m=4.0)
            assert (pair.track_id_a, pair.track_id_b) == (3, 7)

    def test_tentative_tracks_make_no_pairs(self) -> None:
        positions = {1: CourtPoint(x_m=5.0, y_m=5.0), 2: CourtPoint(x_m=5.5, y_m=5.0)}
        frame = self._frame(1, 2, state=TrackState.TENTATIVE)
        assert proximity_pairs(frame, positions, max_distance_m=4.0) == []

    def test_a_player_without_a_position_is_skipped(self) -> None:
        positions = {1: CourtPoint(x_m=5.0, y_m=5.0)}
        assert proximity_pairs(self._frame(1, 2), positions, max_distance_m=4.0) == []
