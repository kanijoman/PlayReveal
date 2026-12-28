"""An analysis does not do again what is already done (#17): the one that was interrupted goes on, and one with another setting
only repeats the steps that it changes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from playreveal.config import Phase1Config
from playreveal.detection.detector import Detector, Found
from playreveal.detection.models import DetectionClass
from playreveal.export.models import GameTimeline
from playreveal.export.track_exporter import read_timeline
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.pipeline import phase1
from playreveal.pipeline.phase1 import Phase1Pipeline
from playreveal.pipeline.steps import AnalysisStep
from tests.functional.test_phase1_pipeline import _make_video_file

pytestmark = pytest.mark.functional

_FRAMES = list(range(50))
_COURT = np.diag([28 / 1280, 15 / 720, 1.0])  # the whole picture is the court

Analyse = Callable[..., GameTimeline]


class _SeesTwo(Detector):
    """Two people who walk along. It notes down the frames that it sees; everything stops, or it fails, at the one asked for."""

    def __init__(self, stops: int | None = None, fails: int | None = None) -> None:
        super().__init__(0.45)
        self._stops, self._fails, self.seen = stops, fails, []

    def load(self) -> None: ...

    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        numbers = [frame.source_frame.index for frame in frames]
        if self._stops in numbers:
            raise KeyboardInterrupt  # what ends a process does not go through `except Exception`
        if self._fails in numbers:
            raise RuntimeError("CUDA error")
        self.seen += numbers
        return [[((x + 3 * n, 200.0, x + 40 + 3 * n, 330.0), DetectionClass.PLAYER, 0.9) for x in (300.0, 380.0)] for n in numbers]


@pytest.fixture()
def analyse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Analyse:
    video = _make_video_file(tmp_path)

    def run(folder: str, detector: Detector, *, court: np.ndarray | None = _COURT, resume: bool = True,
            progress_cb: object = None, **settings: object) -> GameTimeline:
        monkeypatch.setattr(phase1, "build_detector", lambda _: detector)
        cfg = Phase1Config(auto_calibration=False, part_length_s=16 / 25, **settings)  # parts of 16 frames
        result = Phase1Pipeline(cfg).run(
            video, homography_matrix=court, output_dir=tmp_path / folder, resume=resume, progress_cb=progress_cb)  # type: ignore[arg-type]
        assert result.success and result.timeline_path is not None, result.errors
        return read_timeline(result.timeline_path)

    return run


def _same(one: GameTimeline, other: GameTimeline) -> bool:
    return (one.records.equals(other.records) and one.proximity.equals(other.proximity)
            and (one.fps, one.total_frames, one.replays) == (other.fps, other.total_frames, other.replays))


def test_the_one_that_was_interrupted_goes_on_and_ends_as_if_it_had_not_been(analyse: Analyse) -> None:
    in_one_go = analyse("in one go", _SeesTwo())
    assert in_one_go.records.height == 2 * 50 and in_one_go.proximity.height == 48  # nobody is sure of the first two frames
    with pytest.raises(KeyboardInterrupt):
        analyse("game", _SeesTwo(stops=40))
    detector, told = _SeesTwo(), []
    assert _same(analyse("game", detector, progress_cb=lambda *at: told.append(at)), in_one_go)
    assert detector.seen == _FRAMES[32:]
    percentages = [pct for pct, step in told if step == AnalysisStep.DETECTING]
    assert percentages[0] == pytest.approx(8 + 76 * 32 / 50) and percentages[-1] == pytest.approx(84)


@pytest.mark.parametrize(("change", "seen_again", "followed_again"), [
    ({"proximity_max_distance_m": 1.0, "min_track_frames": 60}, [], 0),
    ({"tracker_min_hits": 5}, [], 1),
    ({"confidence_threshold": 0.3}, _FRAMES, 1),
])
def test_another_setting_only_repeats_the_steps_that_it_changes(
    analyse: Analyse, monkeypatch: pytest.MonkeyPatch, change: dict[str, object], seen_again: list[int], followed_again: int
) -> None:
    first = analyse("game", _SeesTwo())
    detector, calls, follow = _SeesTwo(), [], phase1.follow_everyone
    monkeypatch.setattr(phase1, "follow_everyone", lambda *args, **kwargs: calls.append(1) or follow(*args, **kwargs))
    second = analyse("game", detector, **change)
    assert detector.seen == seen_again and len(calls) == followed_again
    assert _same(second, analyse("from scratch", _SeesTwo(), **change))
    assert _same(second, first) == ("confidence_threshold" in change)  # nobody was seen with less


def test_marking_the_court_by_hand_does_not_send_anybody_back_to_the_start(analyse: Analyse) -> None:
    """It is what is left when the camera does not find it, after three quarters of an hour of a match."""
    assert analyse("game", _SeesTwo(), court=None).proximity.height == 0
    detector = _SeesTwo()
    assert analyse("game", detector).proximity.height == 48 and detector.seen == []


def test_who_was_missed_when_the_detector_failed_is_found_by_the_next_one(analyse: Analyse) -> None:
    """An analysis may go well with some frames that did not."""
    missed = analyse("game", _SeesTwo(fails=20), max_failed_frame_ratio=0.5)
    found = analyse("game", _SeesTwo(), max_failed_frame_ratio=0.5)
    assert _same(found, analyse("in one go", _SeesTwo(), max_failed_frame_ratio=0.5))
    assert (missed.records.height, found.records.height) == (98, 100)


def test_it_can_be_asked_for_from_the_start(analyse: Analyse) -> None:
    """To measure how long it takes."""
    first, detector = analyse("game", _SeesTwo()), _SeesTwo()
    assert _same(analyse("game", detector, resume=False), first) and detector.seen == _FRAMES


def test_only_what_the_last_one_used_is_kept(analyse: Analyse, tmp_path: Path) -> None:
    analyse("game", _SeesTwo())
    before = {folder.name for folder in (tmp_path / "game" / "work").iterdir()}
    analyse("game", _SeesTwo(), confidence_threshold=0.3)
    after = {folder.name for folder in (tmp_path / "game" / "work").iterdir()}
    assert len(before) == len(after) == 2 and not before & after
