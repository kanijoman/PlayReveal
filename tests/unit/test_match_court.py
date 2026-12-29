"""Which court an analysis stands on (#20): the one of its own video or, if it is not found there, the one marked by hand."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import playreveal.config as config
from playreveal.broadcast.pictures import PictureLog
from playreveal.camera.calibration import CourtNotFoundError
from playreveal.config import Phase1Config
from playreveal.court.coordinates import still_court
from playreveal.court.models import HomographyMatrix
from playreveal.court.propagation import shot_starts
from playreveal.identification.models import Looks
from playreveal.metrics.quality import CalibrationSource
from playreveal.pipeline import match_court
from playreveal.pipeline.match_court import MatchCourt, find_match_court
from playreveal.pipeline.watching import Part
from playreveal.tables import detections_of
from tests.unit.broadcast_scene import again, on_air, play

pytestmark = pytest.mark.unit

_BY_HAND = HomographyMatrix(matrix=np.diag([0.1, 0.1, 1.0]))
_VIDEO = SimpleNamespace(effective_fps=25.0, metadata=SimpleNamespace(width=1280, height=720))
_CAMERA = SimpleNamespace(score=0.59)


def _calibrating(monkeypatch: pytest.MonkeyPatch, outcome: object) -> None:
    def calibrate(*_: object, **__: object) -> object:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(match_court, "match_camera", calibrate)


def _find(by_hand: HomographyMatrix | None, errors: list[str], **settings: object) -> MatchCourt:
    return find_match_court(_VIDEO, Phase1Config(**settings), by_hand, errors, Path("work"))  # type: ignore[arg-type]


class TestFindMatchCourt:
    def test_the_camera_found_in_the_video_goes_before_the_court_marked_by_hand(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The points are of one frame, and the camera of a broadcast does not stop."""
        _calibrating(monkeypatch, _CAMERA)
        errors: list[str] = []
        court = _find(_BY_HAND, errors)
        assert court.camera is _CAMERA and court.source is CalibrationSource.AUTOMATIC and errors == []

    @pytest.mark.parametrize("why", [
        CourtNotFoundError("no se ve ninguna línea de la pista"), FileNotFoundError("Weights not found: court_lines.pt")])
    def test_when_it_is_not_found_the_analysis_goes_on_and_says_why(
        self, monkeypatch: pytest.MonkeyPatch, why: Exception
    ) -> None:
        _calibrating(monkeypatch, why)
        errors: list[str] = []
        court = _find(None, errors)
        assert court.camera is None and court.source is None
        assert str(why) in errors[0] and "posiciones" in errors[1] and len(errors) == 2

    def test_then_the_court_marked_by_hand_is_better_than_none_with_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _calibrating(monkeypatch, CourtNotFoundError("no se ve ninguna línea de la pista"))
        errors: list[str] = []
        court = _find(_BY_HAND, errors)
        assert court.by_hand is _BY_HAND and court.source is CalibrationSource.MANUAL
        assert "no se mueva" in errors[1] and len(errors) == 2

    def test_any_other_failure_is_not_taken_for_a_hall_without_a_court(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _calibrating(monkeypatch, RuntimeError("CUDA error: out of memory"))
        with pytest.raises(RuntimeError, match="out of memory"):
            _find(_BY_HAND, [])

    @pytest.mark.parametrize(("by_hand", "warnings"), [(_BY_HAND, 0), (None, 1)])
    def test_it_is_not_looked_for_when_that_is_switched_off(
        self, monkeypatch: pytest.MonkeyPatch, by_hand: HomographyMatrix | None, warnings: int
    ) -> None:
        _calibrating(monkeypatch, AssertionError("it was looked for"))
        errors: list[str] = []
        court = _find(by_hand, errors, auto_calibration=False)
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


def _gone_by(pictures: Sequence[np.ndarray], size: int) -> list[Part]:
    """A video of those pictures that has gone by without a camera, in parts of that *size*."""
    parts, cfg = [], Phase1Config()
    for first in range(0, len(pictures), size):
        seen, log = pictures[first : first + size], PictureLog(25.0, cfg.replays, first=first, total=len(pictures))
        cuts = first + np.array(list(shot_starts(log.watch(seen), cfg.court_tracking)), int)
        parts.append(Part(detections_of([]), 40.0 * np.arange(first, first + len(seen)), cuts, np.array([seen[0], seen[-1]]),
                          np.empty(0, int), np.empty((0, 3, 3)), np.empty(0), **log.kept(), **Looks.of_nobody()._asdict()))
    return parts


class TestAcrossAVideo:
    @pytest.mark.parametrize(("by_hand", "known"), [(_BY_HAND, [0, 1, 2]), (None, [])])
    def test_without_a_camera_every_frame_has_the_court_marked_by_hand_if_any(
        self, by_hand: HomographyMatrix | None, known: list[int]
    ) -> None:
        parts = _gone_by([np.zeros((72, 128), np.uint8)] * 3, 2)
        court, replays = MatchCourt(by_hand=by_hand).across(parts, _VIDEO, Phase1Config())
        assert court.frames.tolist() == known and court.cuts == frozenset() and replays == []

    @pytest.mark.parametrize("size", [1000, 200, 90])
    def test_a_replay_has_no_court_wherever_it_comes_from(self, size: int) -> None:
        """It counted as live play (#19): whoever ran in it had run twice as far."""
        shots = [on_air(play(1)), again(play(1)), on_air(play(2))]
        first, end = len(shots[0]), len(shots[0]) + len(shots[1])
        parts = _gone_by([grey for shot in shots for grey in shot], size)
        court, replays = MatchCourt(by_hand=_BY_HAND).across(parts, _VIDEO, Phase1Config())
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
        known = still_court(_BY_HAND, 3 if found.source else 0)
        said = found.verdict(known, 4)
        assert (said["calibration_source"], said["calibration_validated"], said["calibration_score"],
                said["court_frames_ratio"]) == expected
        assert found.verdict(known, 0)["court_frames_ratio"] == 0.0  # a video of no frames
