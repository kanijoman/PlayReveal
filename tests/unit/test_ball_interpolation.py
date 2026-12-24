"""Ball interpolation (#104): a guess is marked, follows the ball, and needs a calibration."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from playreveal.config import Phase1Config
from playreveal.detection.models import DetectionClass
from playreveal.evaluation.annotations import TrackClass
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.pipeline_adapter import timeline_to_prediction
from playreveal.export.models import GameTimeline
from playreveal.metrics.quality import VideoQualityAnalyzer
from playreveal.tracking.ball_interpolation import interpolate_ball_positions
from playreveal.tracking.cleaning import clean_records
from tests.unit.test_ball_state import _ball, _player

pytestmark = pytest.mark.unit

CFG = Phase1Config(min_track_frames=1)


def _balls(records: list) -> list:
    return [r for r in records if r.detection_class == DetectionClass.BALL]


def _held_scene(fps: float, gap_s: float) -> list:
    """A player holding the ball (it moves inside his box) at both ends of a gap of *gap_s* seconds."""
    run = round(0.6 * fps)
    gap = round(gap_s * fps)
    frames = [*range(run), *range(run + gap, 2 * run + gap)]
    balls = [_ball(f, 120 + (f > run) * 30, 200, court=(3.0, 3.0)) for f in frames]
    return _player(range(2 * run + gap)) + balls


class TestInterpolatedBalls:
    def test_interpolated_box_follows_the_ball_and_is_marked_regression(self) -> None:
        """Symptom: 39 synthetic balls all carrying the anchor's frozen box, indistinguishable from detections."""
        records = _player(range(41)) + [_ball(0, 110, 110, (3.0, 3.0)), _ball(40, 190, 150, (7.0, 3.0))]
        out = interpolate_ball_positions(records, fps=25.0)
        balls = {r.frame_idx: r for r in _balls(out)}
        assert len(balls) == 41
        assert balls[20].bbox.center == pytest.approx((150.0, 130.0))
        assert not balls[0].interpolated and not balls[40].interpolated
        assert all(r.interpolated for f, r in balls.items() if 0 < f < 40)

    def test_a_guess_carries_the_instant_of_its_frame_regression(self) -> None:
        """Symptom: its instant was frame / fps, so in a broadcast whose first frame lasts 0.4 s the guess came
        before the ball it follows (#197)."""
        late = [_ball(f, 110 + f, 110, (3.0 + f / 10, 3.0)) for f in (10, 14)]
        late = [r.model_copy(update={"timestamp_ms": 389.0 + 40.0 * r.frame_idx}) for r in late]
        balls = _balls(interpolate_ball_positions(_player(range(20)) + late, fps=25.0))
        instants = [r.timestamp_ms for r in sorted(balls, key=lambda r: r.frame_idx)]
        assert instants == pytest.approx([389.0 + 40.0 * f for f in range(10, 15)])

    def test_interpolation_does_not_run_without_a_calibration_regression(self) -> None:
        """Without homography every court_pos was (0, 0): the speed check always passed and any gap was filled."""
        records = [r.model_copy(update={"court_pos": None}) for r in (
            *_player(range(41)), _ball(0, 110, 110, (0.0, 0.0)), _ball(40, 190, 150, (0.0, 0.0)))]
        assert len(_balls(clean_records(records, fps=25.0, cfg=CFG, stretches=[]))) == 2
        assert len(_balls(interpolate_ball_positions(records, fps=25.0))) == 2  # nothing is known at either end

    @pytest.mark.parametrize("fps", [10.0, 25.0, 50.0])
    def test_gap_limit_is_in_seconds_not_frames(self, fps: float) -> None:
        within = _balls(clean_records(_held_scene(fps, 2.0), fps=fps, cfg=CFG, stretches=[range(1000)]))
        beyond = _balls(clean_records(_held_scene(fps, 3.0), fps=fps, cfg=CFG, stretches=[range(1000)]))
        assert any(r.interpolated for r in within)
        assert not any(r.interpolated for r in beyond)


    @pytest.mark.parametrize(("anchor_gap_frames", "interpolated"), [(57, True), (58, False)])
    def test_gap_limit_never_rounds_up_regression(self, anchor_gap_frames: int, interpolated: bool) -> None:
        """Review of #143: at 24 fps round(2.4 * 24) = 58 frames let a 2.417 s gap through."""
        fps, run = 24.0, 15
        frames = [*range(run), *range(run - 1 + anchor_gap_frames, 2 * run - 1 + anchor_gap_frames)]
        balls = [_ball(f, 120 + (f > run) * 30, 200, court=(3.0, 3.0)) for f in frames]
        records = _player(range(frames[-1] + 1)) + balls
        out = _balls(clean_records(records, fps=fps, cfg=CFG, stretches=[range(1000)]))
        assert any(r.interpolated for r in out) is interpolated


class TestInterpolatedBallsAreNotEvidence:
    @staticmethod
    def _timeline(records: list, total: int) -> GameTimeline:
        return GameTimeline(video_path="v.mp4", processed_at=datetime.now(UTC), fps=25.0,
                            total_frames=total, records=records, proximity_records=[])

    def test_visibility_counts_detected_frames_only_regression(self) -> None:
        """Symptom: a ball seen in 10 of 100 frames reported 0.91 visibility once the gaps were filled."""
        detected = [_ball(f, 110, 110, (3.0, 3.0)) for f in (0, 99)]
        records = _player(range(100)) + detected
        filled = interpolate_ball_positions(records, fps=25.0)
        report = VideoQualityAnalyzer().analyze(self._timeline(filled, 100), CFG)
        assert report.ball_visibility_ratio == pytest.approx(0.02)

    def test_bench_prediction_leaves_interpolated_balls_out(self) -> None:
        records = interpolate_ball_positions(
            _player(range(11)) + [_ball(0, 110, 110, (3.0, 3.0)), _ball(10, 150, 110, (3.5, 3.0))], fps=25.0)
        clip = BenchClip(id="c", game_id="g", file="c.mp4", fps=25.0, width=1280, height=720, frames=11,
                         sha256="0" * 64, kind="broadcast", source="s", rights="r")
        prediction = timeline_to_prediction(self._timeline(records, 11), clip=clip)
        assert sorted(b.frame for b in prediction.boxes if b.cls == TrackClass.BALL) == [1, 11]
