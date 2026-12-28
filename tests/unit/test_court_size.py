"""What a court that does not measure 28 x 15 m changes after its camera is found (#191): the positions are real metres,
and with them goes the size of the court."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from playreveal.camera.path import CameraPath
from playreveal.config import MotionConfig, Phase1Config, PlayFilterConfig
from playreveal.court.coordinates import VideoCourt, still_court
from playreveal.court.landmarks import COURT_LANDMARKS, landmarks_of
from playreveal.court.models import OFFICIAL_COURT, CourtSize, HomographyMatrix
from playreveal.evaluation.metrics import reprojection_scores
from playreveal.evaluation.predictions import ClipPrediction, load_prediction, save_prediction
from playreveal.export.track_exporter import TrackExporter, read_timeline
from playreveal.metrics.quality import VideoQualityAnalyzer
from playreveal.pipeline.timeline import timeline_of
from playreveal.signals.enrichment import enrich_video
from playreveal.tracking.ball_interpolation import interpolate_ball
from playreveal.tracking.play_filter import filter_in_play
from tests.tables import ball, draft, rec, rows, tracks
from tests.unit.camera_scene import panning_camera

pytestmark = pytest.mark.unit

_SMALL = CourtSize(26.0, 14.0)
_TEN_PX_A_METRE = HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0]))


def _court(size: CourtSize) -> VideoCourt:
    return VideoCourt(np.arange(60), lambda _, pixels: _TEN_PX_A_METRE.apply(pixels), size=size)


def _standing(track_id: int, x_m: float, y_m: float, frames: int = 60) -> list:
    return [rec(track_id, i, None, box=(x_m * 10 - 2, y_m * 10 - 9, x_m * 10 + 2, y_m * 10)) for i in range(frames)]


class TestWhoIsOnTheCourt:
    """Someone one metre behind the baseline of a court of 26 m is at x = 27, inside one of 28."""

    @pytest.mark.parametrize(("size", "inside"), [(_SMALL, False), (OFFICIAL_COURT, True)])
    def test_the_records(self, size: CourtSize, inside: bool) -> None:
        found = rows(enrich_video(tracks(_standing(1, 27.0, 6.0, 1)), _court(size), [], fps=25.0, cfg=MotionConfig()))
        assert [r.is_in_court for r in found] == [inside] and found[0].place == pytest.approx((27.0, 6.0))

    @pytest.mark.parametrize(("size", "inside"), [(_SMALL, False), (OFFICIAL_COURT, True)])
    def test_the_ball_that_nobody_saw(self, size: CourtSize, inside: bool) -> None:
        seen = draft([ball(0, (110, 110), (27.0, 3.0), holder=1), ball(2, (110, 110), (27.0, 3.0), holder=2),
                      *(rec(1, f) for f in range(3))])
        added = rows(interpolate_ball(seen, fps=25.0, cfg=Phase1Config(), court=size)[seen.height :])
        assert [r.is_in_court for r in added] == [inside]

    @pytest.mark.parametrize(("size", "kept"), [(_SMALL, 0), (OFFICIAL_COURT, 60)])
    def test_the_bench_is_as_near_as_the_court_ends(self, size: CourtSize, kept: int) -> None:
        records = draft([rec(1, f, (29.0, 7.0)) for f in range(60)])
        cfg = PlayFilterConfig(margin_m=2.0)
        assert filter_in_play(records, fps=10.0, config=cfg, court=size).height == kept


class TestWhatIsDelivered:
    @staticmethod
    def _timeline(court: VideoCourt):  # noqa: ANN205
        seen = tracks([*_standing(1, 10.0, 6.0), *_standing(2, 29.0, 6.0)])
        return timeline_of(Path("v.mp4"), 25.0, seen, np.arange(60) * 40.0, court, [], Phase1Config())

    def test_the_timeline_and_the_report_say_what_the_court_measures(self, tmp_path: Path) -> None:
        timeline = self._timeline(_court(_SMALL))
        assert set(timeline.records["track_id"]) == {1}  # the other one is three metres behind the baseline
        kept = read_timeline(TrackExporter(tmp_path).export_timeline(timeline))
        report = VideoQualityAnalyzer().analyze(timeline, Phase1Config())
        assert (kept.court_length_m, kept.court_width_m) == (report.court_length_m, report.court_width_m) == _SMALL

    def test_a_court_marked_by_hand_is_taken_for_an_official_one(self) -> None:
        timeline = self._timeline(still_court(_TEN_PX_A_METRE, 60))
        assert (timeline.court_length_m, timeline.court_width_m) == OFFICIAL_COURT

    def test_without_a_court_there_is_no_size(self) -> None:
        timeline = self._timeline(VideoCourt())
        assert timeline.court_length_m is None and timeline.court_width_m is None

    def test_the_camera_gives_its_court_to_the_video(self) -> None:
        views = panning_camera(3, court=_SMALL)
        assert CameraPath(np.arange(3), views, ()).court((1280, 720)).size == _SMALL


class TestBench:
    def test_each_end_keeps_its_measures(self) -> None:
        small = {mark.id: (mark.x_m, mark.y_m) for mark in landmarks_of(_SMALL)}
        assert landmarks_of(OFFICIAL_COURT) == COURT_LANDMARKS and len(small) == len(COURT_LANDMARKS)
        expected = {"c_tr": (26, 14), "m_c": (13, 7), "ft_l_c": (5.8, 7), "ft_r_c": (20.2, 7), "3p_r_t": (26, 13.1), "3p_r_c": (17.675, 7)}
        assert {name: small[name] for name in expected} == {name: pytest.approx(place) for name, place in expected.items()}

    def test_the_marks_are_compared_with_the_court_that_was_measured(self) -> None:
        marks = {1: {mark.id: (mark.x_m * 10, mark.y_m * 10) for mark in landmarks_of(_SMALL)}}
        matrices = {1: _TEN_PX_A_METRE.matrix}
        right, wrong = reprojection_scores(marks, matrices, _SMALL), reprojection_scores(marks, matrices)
        assert right is not None and right.mean_m == pytest.approx(0.0, abs=1e-9)
        assert wrong is not None and wrong.mean_m is not None and wrong.mean_m > 0.5

    def test_a_prediction_keeps_the_size_and_those_of_before_have_the_official_one(self, tmp_path: Path) -> None:
        save_prediction(ClipPrediction(clip_id="c1", court=_SMALL), tmp_path)
        assert load_prediction(tmp_path, clip_id="c1").court == _SMALL
        save_prediction(ClipPrediction(clip_id="c1"), tmp_path)
        (tmp_path / "court.json").unlink()
        assert load_prediction(tmp_path, clip_id="c1").court == OFFICIAL_COURT
