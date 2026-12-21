"""Unit tests for bench metrics (playreveal/evaluation/metrics.py)."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    AnnotatedEvent,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackClass,
)
from playreveal.evaluation.metrics import (
    ball_scores,
    event_scores,
    reprojection_scores,
    scored_frames,
    tracking_scores,
)

pytestmark = pytest.mark.unit

_N_FRAMES = 10


def _track(track_id: int, x0: float, cls: TrackClass = TrackClass.PLAYER,
           frames: range = range(1, _N_FRAMES + 1)) -> list[AnnotatedBox]:
    return [
        AnnotatedBox(frame=f, track_id=track_id, x=x0 + 5 * f, y=100, w=40, h=90, cls=cls)
        for f in frames
    ]


def _relabel(boxes: list[AnnotatedBox], track_id: int) -> list[AnnotatedBox]:
    return [b.model_copy(update={"track_id": track_id}) for b in boxes]


class TestTrackingScores:
    def test_perfect_tracking_scores_one(self) -> None:
        gt = _track(1, 0) + _track(2, 300)
        pred = _relabel(_track(1, 0), 11) + _relabel(_track(2, 300), 12)
        scores = tracking_scores(gt, pred, iou_threshold=0.5)
        assert scores is not None
        assert scores.hota == pytest.approx(1.0)
        assert scores.idf1 == pytest.approx(1.0)
        assert scores.mota == pytest.approx(1.0)
        assert scores.id_switches == 0

    def test_identity_swap_lowers_idf1(self) -> None:
        gt = _track(1, 0)
        first, second = gt[:5], gt[5:]
        pred = _relabel(first, 11) + _relabel(second, 12)
        scores = tracking_scores(gt, pred, iou_threshold=0.5)
        assert scores is not None
        assert scores.id_switches == 1
        assert scores.idf1 < 1.0

    def test_other_people_are_neither_misses_nor_false_positives(self) -> None:
        gt = _track(1, 0) + _track(2, 600, TrackClass.OTHER_PERSON)
        pred = _relabel(_track(1, 0), 11) + _relabel(_track(2, 600), 12)
        scores = tracking_scores(gt, pred, iou_threshold=0.5)
        assert scores is not None and scores.mota == pytest.approx(1.0)
        assert scores.gt_detections == _N_FRAMES

    def test_balls_and_hoops_are_not_scored_as_people(self) -> None:
        gt = _track(1, 0) + _track(5, 600, TrackClass.BALL)
        pred = _relabel(_track(1, 0), 11) + _relabel(_track(5, 600, TrackClass.BALL), 15)
        scores = tracking_scores(gt, pred, iou_threshold=0.5)
        assert scores is not None and scores.mota == pytest.approx(1.0)

    def test_no_predictions_score_zero(self) -> None:
        scores = tracking_scores(_track(1, 0), [], iou_threshold=0.5)
        assert scores is not None
        assert (scores.hota, scores.idf1, scores.mota) == (0.0, 0.0, 0.0)

    def test_without_people_in_the_ground_truth_returns_none(self) -> None:
        assert tracking_scores(_track(5, 0, TrackClass.BALL), _track(1, 0), iou_threshold=0.5) is None

    def test_only_scored_frames_count(self) -> None:
        gt = _track(1, 0)
        pred = _relabel(gt[:5], 11)  # nothing predicted on frames 6-10 (a replay)
        scores = tracking_scores(gt, pred, iou_threshold=0.5, frames=set(range(1, 6)))
        assert scores is not None and scores.mota == pytest.approx(1.0)


class TestScoredFrames:
    def test_without_segments_every_frame_counts(self) -> None:
        assert scored_frames(ClipAnnotation(clip_id="c")) is None

    def test_only_live_frames_count(self) -> None:
        annotation = ClipAnnotation(clip_id="c", segments=[
            Segment(start=1, end=3, kind=SegmentKind.LIVE),
            Segment(start=4, end=5, kind=SegmentKind.REPLAY),
            Segment(start=6, end=7, kind=SegmentKind.LIVE),
        ])
        assert scored_frames(annotation) == {1, 2, 3, 6, 7}


class TestBallScores:
    def _ball(self, frame: int, x: float, track_id: int = 1) -> AnnotatedBox:
        return AnnotatedBox(frame=frame, track_id=track_id, x=x, y=50, w=20, h=20,
                            cls=TrackClass.BALL)

    @pytest.mark.parametrize(
        ("pred_x", "expected_recall"),
        [(100.0, 1.0), (115.0, 1.0), (125.0, 0.0)],  # match radius = 1.0 × 20 px
    )
    def test_match_radius_scales_with_ball_size(self, pred_x: float, expected_recall: float) -> None:
        scores = ball_scores([self._ball(1, 100)], [self._ball(1, pred_x, 9)], match_factor=1.0)
        assert scores is not None and scores.recall == expected_recall

    def test_recall_and_precision(self) -> None:
        gt = [self._ball(1, 100), self._ball(2, 100)]
        pred = [self._ball(1, 100, 9), self._ball(3, 100, 9)]
        scores = ball_scores(gt, pred, match_factor=1.0)
        assert scores is not None
        assert scores.recall == pytest.approx(0.5)
        assert scores.precision == pytest.approx(0.5)

    def test_without_ball_ground_truth_returns_none(self) -> None:
        assert ball_scores(_track(1, 0), [], match_factor=1.0) is None

    def test_a_frame_with_two_ground_truth_balls_is_hit_by_either_regression(self) -> None:
        """#131: only the last ball of a frame was kept, so an exact prediction on the other
        one (bfl-zamora-1, frames 346-352: game ball 11 and cart ball 25) scored recall 0."""
        gt = [self._ball(1, 100, track_id=11), self._ball(1, 400, track_id=25)]
        pred = [self._ball(1, 100, track_id=9)]
        scores = ball_scores(gt, pred, match_factor=1.0)
        assert scores is not None
        assert (scores.recall, scores.precision, scores.gt_frames) == (1.0, 1.0, 1)

    def test_no_predictions_means_no_precision_regression(self) -> None:
        """#131: «0.000» precision with not a single prediction read as a measured failure."""
        scores = ball_scores([self._ball(1, 100)], [], match_factor=1.0)
        assert scores is not None
        assert scores.precision is None and scores.recall == 0.0


class TestReprojectionScores:
    _IDS = ("c_bl", "c_br", "c_tr", "c_tl", "m_c", "ft_l_b")

    def _pixels(self, scale: float = 40.0) -> dict[str, tuple[float, float]]:
        return {
            lid: (100 + scale * LANDMARKS_BY_ID[lid].x_m, 700 - scale * LANDMARKS_BY_ID[lid].y_m)
            for lid in self._IDS
        }

    def _homography(self, shift_x_m: float = 0.0) -> np.ndarray:
        # pixel -> court: x = (u - 100) / 40 + shift, y = (700 - v) / 40
        return np.array([[1 / 40, 0, -100 / 40 + shift_x_m], [0, -1 / 40, 700 / 40], [0, 0, 1]])

    def test_exact_homography_has_zero_error(self) -> None:
        scores = reprojection_scores({1: self._pixels()}, {1: self._homography()})
        assert scores is not None
        assert scores.mean_m == pytest.approx(0.0, abs=1e-9)
        assert scores.frames_evaluated == 1

    def test_error_is_measured_in_metres(self) -> None:
        scores = reprojection_scores({1: self._pixels()}, {1: self._homography(shift_x_m=0.5)})
        assert scores is not None
        assert scores.mean_m == pytest.approx(0.5)
        assert scores.p90_m == pytest.approx(0.5)

    def test_frames_without_homography_reduce_coverage(self) -> None:
        scores = reprojection_scores({1: self._pixels(), 2: self._pixels()}, {1: self._homography()})
        assert scores is not None
        assert (scores.frames_evaluated, scores.frames_annotated) == (1, 2)

    def test_no_homography_at_all(self) -> None:
        scores = reprojection_scores({1: self._pixels()}, {})
        assert scores is not None
        assert scores.frames_evaluated == 0 and scores.mean_m is None

    def test_without_keypoints_returns_none(self) -> None:
        assert reprojection_scores({}, {1: self._homography()}) is None


class TestEventScores:
    def _ev(self, frame: int, kind: str = "shot") -> AnnotatedEvent:
        return AnnotatedEvent(frame=frame, kind=kind)

    def test_events_match_within_tolerance_and_kind(self) -> None:
        gt = [self._ev(100), self._ev(200), self._ev(300, "rebound")]
        pred = [self._ev(110), self._ev(260), self._ev(300, "shot"), self._ev(102)]
        scores = event_scores(gt, pred, tolerance_frames=30)
        assert scores is not None
        assert scores.recall == pytest.approx(1 / 3)  # only frame 100 matches (once)
        assert scores.precision == pytest.approx(1 / 4)

    def test_without_ground_truth_events_returns_none(self) -> None:
        assert event_scores([], [self._ev(1)], tolerance_frames=30) is None

    def test_no_predictions_gives_zero_f1_and_no_precision(self) -> None:
        scores = event_scores([self._ev(1)], [], tolerance_frames=30)
        assert scores is not None and scores.f1 == 0.0 and scores.precision is None

    def test_only_events_in_the_scored_frames_count(self) -> None:
        """#129: a shot and its replay, both predicted, scored precision 0.5 when the replay counted."""
        both = [self._ev(2), self._ev(9)]
        scores = event_scores(both, both, tolerance_frames=1, frames={1, 2, 3})
        assert scores is not None
        assert (scores.precision, scores.recall) == (1.0, 1.0)
        assert (scores.gt_events, scores.pred_events) == (1, 1)

    def test_a_ground_truth_with_events_only_outside_the_scored_frames_has_nothing_to_score(self) -> None:
        assert event_scores([self._ev(9)], [self._ev(9)], tolerance_frames=1, frames={1, 2}) is None
