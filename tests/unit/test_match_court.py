"""Which court an analysis stands on (#20): the one of its own video or, if it is not found there, the one marked by hand."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import playreveal.config as config
from playreveal.camera.calibration import CourtNotFoundError
from playreveal.config import Phase1Config
from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.models import HomographyMatrix
from playreveal.ingestion.video_reader import VideoFrame
from playreveal.metrics.quality import CalibrationSource
from playreveal.pipeline import match_court
from playreveal.pipeline.match_court import MatchCourt, find_match_court
from tests.unit.broadcast_scene import again, on_air, play

pytestmark = pytest.mark.unit

_BY_HAND = CourtCoordinateTransformer(HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0])))
_VIDEO = SimpleNamespace(effective_fps=25.0, metadata=SimpleNamespace(width=1280, height=720))
_CAMERA = SimpleNamespace(score=0.59)


def _calibrating(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    def calibrate(*_: object, **__: object) -> object:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(match_court, "calibrate_video", calibrate)


class TestFindMatchCourt:
    def test_the_camera_found_in_the_video_goes_before_the_court_marked_by_hand(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The points are of one frame, and the camera of a broadcast does not stop."""
        _calibrating(monkeypatch, _CAMERA)
        errors: list[str] = []
        court = find_match_court(_VIDEO, Phase1Config(), _BY_HAND, errors)
        assert court.camera is _CAMERA and court.source is CalibrationSource.AUTOMATIC and errors == []

    @pytest.mark.parametrize("why", [
        CourtNotFoundError("no se ve ninguna línea de la pista"), FileNotFoundError("Weights not found: court_lines.pt")])
    def test_when_it_is_not_found_the_analysis_goes_on_and_says_why(
        self, monkeypatch: pytest.MonkeyPatch, why: Exception
    ) -> None:
        _calibrating(monkeypatch, why)
        errors: list[str] = []
        court = find_match_court(_VIDEO, Phase1Config(), None, errors)
        assert court.camera is None and court.source is None
        assert str(why) in errors[0] and "posiciones" in errors[1] and len(errors) == 2

    def test_then_the_court_marked_by_hand_is_better_than_none_with_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _calibrating(monkeypatch, CourtNotFoundError("no se ve ninguna línea de la pista"))
        errors: list[str] = []
        court = find_match_court(_VIDEO, Phase1Config(), _BY_HAND, errors)
        assert court.by_hand is _BY_HAND and court.source is CalibrationSource.MANUAL
        assert "no se mueva" in errors[1] and len(errors) == 2

    def test_any_other_failure_is_not_taken_for_a_hall_without_a_court(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _calibrating(monkeypatch, RuntimeError("CUDA error: out of memory"))
        with pytest.raises(RuntimeError, match="out of memory"):
            find_match_court(_VIDEO, Phase1Config(), _BY_HAND, [])

    @pytest.mark.parametrize(("by_hand", "warnings"), [(_BY_HAND, 0), (None, 1)])
    def test_it_is_not_looked_for_when_that_is_switched_off(
        self, monkeypatch: pytest.MonkeyPatch, by_hand: CourtCoordinateTransformer | None, warnings: int
    ) -> None:
        _calibrating(monkeypatch, AssertionError("it was looked for"))
        errors: list[str] = []
        court = find_match_court(_VIDEO, Phase1Config(auto_calibration=False), by_hand, errors)
        assert court.by_hand is by_hand and len(errors) == warnings

    @pytest.mark.parametrize(("value", "expected"), [(None, True), ("false", False), ("1", True)])
    def test_it_can_be_switched_off_in_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
    ) -> None:
        monkeypatch.setattr(config, "_default_config", None)
        monkeypatch.delenv("PLAYREVEAL_AUTO_CALIBRATION", raising=False)
        if value is not None:
            monkeypatch.setenv("PLAYREVEAL_AUTO_CALIBRATION", value)
        assert config.get_config().auto_calibration is expected


class TestWatch:
    @staticmethod
    def _frames(count: int, gone: list[int]) -> Callable[[], object]:
        def frames() -> object:
            for i in range(count):
                yield VideoFrame(index=i, timestamp_ms=40.0 * i, bgr=np.zeros((72, 128, 3), np.uint8))
                gone.append(i)

        return frames

    @pytest.mark.parametrize(("by_hand", "known"), [(_BY_HAND, [0, 1, 2]), (None, [])])
    def test_without_a_camera_every_frame_goes_by_and_has_the_court_marked_by_hand_if_any(
        self, by_hand: CourtCoordinateTransformer | None, known: list[int]
    ) -> None:
        gone: list[int] = []
        court, replays = MatchCourt(by_hand=by_hand).watch(self._frames(3, gone)(), _VIDEO, Phase1Config())
        assert gone == [0, 1, 2] and list(court.frames) == known and court.cuts == frozenset() and replays == []

    def test_a_replay_has_no_court_wherever_it_comes_from(self) -> None:
        """It counted as live play (#19): whoever ran in it had run twice as far."""
        shots = [on_air(play(1)), again(play(1)), on_air(play(2))]
        first, end = len(shots[0]), len(shots[0]) + len(shots[1])
        frames = (VideoFrame(index=i, timestamp_ms=40.0 * i, bgr=cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
                  for i, grey in enumerate(grey for shot in shots for grey in shot))
        court, replays = MatchCourt(by_hand=_BY_HAND).watch(frames, _VIDEO, Phase1Config())
        assert replays == [range(first, end)] and court.cuts == {first, end}
        assert court.stretches == [range(0, first), range(end, end + len(shots[2]))]

    @pytest.mark.parametrize(("found", "expected"), [
        (MatchCourt(camera=_CAMERA), (CalibrationSource.AUTOMATIC, True, 0.59, 0.75)),
        (MatchCourt(by_hand=_BY_HAND), (CalibrationSource.MANUAL, None, None, 0.75)),
        (MatchCourt(), (None, None, None, 0.0)),
    ])
    def test_the_report_says_where_the_court_comes_from_and_how_much_it_covers(
        self, found: MatchCourt, expected: tuple[object, ...]
    ) -> None:
        known = match_court.VideoCourt(dict.fromkeys(range(3 if found.source else 0), _BY_HAND))
        said = found.verdict(known, 4)
        assert (said["calibration_source"], said["calibration_validated"], said["calibration_score"],
                said["court_frames_ratio"]) == expected
        assert found.verdict(known, 0)["court_frames_ratio"] == 0.0  # a video of no frames
