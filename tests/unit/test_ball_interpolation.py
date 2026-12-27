"""Ball interpolation (#104): a guess is marked, follows the ball, and needs a calibration."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from playreveal.config import MotionConfig, Phase1Config
from playreveal.court.models import COURT_WIDTH_M
from playreveal.detection.models import DetectionClass
from playreveal.evaluation.annotations import TrackClass
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.pipeline_adapter import timeline_to_prediction
from playreveal.export.models import EnrichedTrackRecord, GameTimeline
from playreveal.metrics.quality import VideoQualityAnalyzer
from playreveal.tracking.ball_interpolation import interpolate_ball_positions
from playreveal.tracking.cleaning import clean_records
from tests.unit.test_ball_state import _PLAYER_BOX, _ball, _player, _rec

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


_OTHER_BOX = (400.0, 100.0, 460.0, 280.0)


def _running(frame: int) -> EnrichedTrackRecord:
    """A player who steps off the court and comes back: another place and another movement in every frame."""
    x, y = 10.0 + frame / 5, COURT_WIDTH_M + 0.1 - ((frame - 15) / 10) ** 2
    return _rec(1, frame, _PLAYER_BOX, (x, y), velocity=4.0 + frame / 10).model_copy(update={
        "acceleration_ms2": 2.5 - frame / 10, "heading_deg": 60.0 - 4 * frame, "is_in_court": y <= COURT_WIDTH_M})


def _two(place: tuple[float, float]) -> list[EnrichedTrackRecord]:
    """Two players standing still, the second one at *place*."""
    return [r for f in range(30) for r in (_rec(1, f, _PLAYER_BOX, (10.0, 5.0)), _rec(2, f, _OTHER_BOX, place))]


def _guesses(players: list[EnrichedTrackRecord], *, then: int = 1, cfg: Phase1Config = CFG) -> list[EnrichedTrackRecord]:
    """The ball is ten frames in the hands of player 1, ten more unseen and the last ten in those of player *then*."""
    balls = [_ball(f, 130.0 if f < 10 or then == 1 else 430.0, 200, court=(3.0, 3.0))
             for f in (*range(10), *range(20, 30))]
    guesses = [r for r in clean_records(players + balls, fps=25.0, cfg=cfg, stretches=[range(30)]) if r.interpolated]
    assert [r.frame_idx for r in guesses] == list(range(10, 20))
    return guesses


def _how(record: EnrichedTrackRecord) -> tuple:
    return record.velocity_ms, record.acceleration_ms2, record.heading_deg, record.is_stationary


class TestWhereTheGuessIsAndHowItMoves:
    """#206. Symptoms: whatever the ball did, the guess had heading 0, was moving and was on the court; and while nobody
    saw it in the hands of the same player, it went straight at the speed of a jump of his box, up to 10 m/s."""

    def test_in_the_same_hands_it_is_with_him_and_moves_like_him_regression(self) -> None:
        him = [_running(f) for f in range(30)]
        assert {r.is_in_court for r in him[10:20]} == {True, False}
        assert [(r.court_pos, r.is_in_court, _how(r)) for r in _guesses(him)] == [
            (r.court_pos, r.is_in_court, _how(r)) for r in him[10:20]]

    def test_where_he_has_no_place_either_nobody_knows_how_it_moves(self) -> None:
        """A movement nobody measured is None (#144). The place is on the way between the two detections."""
        hidden, beyond_the_horizon = 14, 15
        him = {f: _running(f) for f in range(30) if f != hidden}
        him[beyond_the_horizon] = him[beyond_the_horizon].model_copy(update={
            "court_pos": None, "velocity_ms": None, "acceleration_ms2": 0.0, "heading_deg": None, "is_stationary": None})
        watching = [_rec(2, f, _OTHER_BOX, (20.0, 5.0)) for f in range(30)]
        for guess in _guesses([*him.values(), *watching]):
            f = guess.frame_idx
            assert guess.court_pos.x_m == pytest.approx(10.0 + f / 5)
            assert _how(guess) == ((None, 0.0, None, None) if f in (hidden, beyond_the_horizon) else _how(_running(f)))

    @pytest.mark.parametrize(("place", "metres", "heading", "still", "outside"), [
        pytest.param((13.0, 9.0), 5.0, 53.13, False, 0, id="across the court"),
        pytest.param((10.0, 5.1), 0.1, 90.0, True, 0, id="handed over"),
        pytest.param((10.0, -3.0), 8.0, -90.0, False, 4, id="off the court"),
    ])
    def test_from_one_player_to_another_it_goes_straight_regression(
        self, place: tuple[float, float], metres: float, heading: float, still: bool, outside: int,
    ) -> None:
        guesses = _guesses(_two(place), then=2)
        assert [r.velocity_ms for r in guesses] == pytest.approx([metres / 0.44] * 10)
        assert [r.heading_deg for r in guesses] == pytest.approx([heading] * 10, abs=0.01)
        assert all(r.is_stationary is still and r.acceleration_ms2 == 0.0 for r in guesses)
        assert [r.is_in_court for r in guesses] == [True] * (10 - outside) + [False] * outside

    @pytest.mark.parametrize(("stationary_ms", "still"), [(0.23, True), (0.22, False)])
    def test_how_slow_is_standing_still_is_set_in_the_configuration(self, stationary_ms: float, still: bool) -> None:
        """Ten centimetres in 0.44 s are 0.227 m/s."""
        cfg = CFG.model_copy(update={"motion": MotionConfig(stationary_ms=stationary_ms)})
        assert all(r.is_stationary is still for r in _guesses(_two((10.0, 5.1)), then=2, cfg=cfg))


class TestInterpolatedBallsAreNotEvidence:
    @staticmethod
    def _timeline(records: list, total: int) -> GameTimeline:
        return GameTimeline(video_path="v.mp4", processed_at=datetime.now(UTC), fps=25.0,
                            total_frames=total, records=records, proximity_records=[])

    def test_visibility_counts_detected_frames_only_regression(self) -> None:
        """Symptom: a ball seen in 10 of 100 frames reported 0.91 visibility once the gaps were filled."""
        detected = [_ball(f, 110, 110, (3.0, 3.0)) for f in range(0, 100, 10)]
        filled = interpolate_ball_positions(_player(range(100)) + detected, fps=25.0)
        assert len(_balls(filled)) == 91
        report = VideoQualityAnalyzer().analyze(self._timeline(filled, 100), CFG)
        assert report.ball_visibility_ratio == pytest.approx(0.1)

    def test_bench_prediction_leaves_interpolated_balls_out(self) -> None:
        records = interpolate_ball_positions(
            _player(range(11)) + [_ball(0, 110, 110, (3.0, 3.0)), _ball(10, 150, 110, (3.5, 3.0))], fps=25.0)
        clip = BenchClip(id="c", game_id="g", file="c.mp4", fps=25.0, width=1280, height=720, frames=11,
                         sha256="0" * 64, kind="broadcast", source="s", rights="r")
        prediction = timeline_to_prediction(self._timeline(records, 11), clip=clip)
        assert sorted(b.frame for b in prediction.boxes if b.cls == TrackClass.BALL) == [1, 11]
