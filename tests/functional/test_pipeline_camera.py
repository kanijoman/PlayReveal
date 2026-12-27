"""The analysis of a match whose camera turns and zooms (#20): everyone is on the court where they stand, all the time."""

from __future__ import annotations

import json
import weakref
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.camera.video import keyframe_numbers
from playreveal.config import CameraConfig, Phase1Config
from playreveal.detection.failures import FailureTally
from playreveal.detection.models import Detection, DetectionBatch, DetectionClass
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.ingestion.video_reader import VideoReader
from playreveal.metrics.quality import CalibrationSource
from playreveal.pipeline.phase1 import Phase1Pipeline, Phase1Result
from playreveal.pipeline.steps import AnalysisStep
from playreveal.signals.enrichment import enrich_video
from playreveal.tracking.models import TrackFrame
from tests.unit.camera_scene import box_at, line_labels, panning_camera, pictures_of
from tests.unit.test_camera_video import FakeLines

pytestmark = pytest.mark.functional

_SIZE, _FPS = (1280, 720), 25.0  # of the video: twice as large as the pictures the camera is followed in
_CAMERA = panning_camera(200)
_PLAY, _ADS, _BACK, _REPLAY = range(100), range(100, 120), range(120, 160), range(160, 200)  # frames of the four shots
_AGAIN = [40 + 3 * k // 2 for k in range(40)]  # the frames of the first play that the replay shows, half as fast again
_LOOKS = _CAMERA.take([*range(100), *range(20), *range(150, 190), *_AGAIN])  # the ads are of another hall
_CFG = CameraConfig(keyframe_every_s=0.32, search_cameras=10_000)


def _people(frame: int) -> list[tuple[float, float]]:
    """Someone who runs along the court at 5 m/s, where the camera looks; someone who waits, and someone beyond the
    far sideline."""
    if frame in _REPLAY:
        return _people(_AGAIN[frame - _REPLAY.start])
    shot, x, speed = next(s for s in ((_PLAY, 5.0, 5.0), (_ADS, 5.0, 5.0), (_BACK, 14.0, -5.0)) if frame in s[0])
    return [(x + speed * (frame - shot.start) / _FPS, 6.0), (14.0, 10.5), (13.0, 19.0)]


class SeesEveryone:
    """The detector: a box for each person in the picture."""

    def __init__(self) -> None:
        self.failures = FailureTally()

    def load(self) -> None: ...

    def detect(self, processed: ProcessedFrame) -> DetectionBatch:
        frame = processed.source_frame
        boxes = [box_at(_LOOKS.take([frame.index]), x, y, _SIZE) for x, y in _people(frame.index)]
        return DetectionBatch(frame_idx=frame.index, timestamp_ms=frame.timestamp_ms, detections=[
            Detection(bbox=box, detection_class=DetectionClass.PLAYER, confidence=0.9, frame_idx=frame.index,
                      timestamp_ms=frame.timestamp_ms)
            for box in boxes if box.x_min > 0 and box.x_max < _SIZE[0] and box.y_max < _SIZE[1]])


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("match") / "match.mp4"
    shots = [*pictures_of(_LOOKS.take(_PLAY), 1), *pictures_of(_LOOKS.take(_ADS), 2),
             *pictures_of(_LOOKS.take([*_BACK, *_REPLAY]), 1)]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), _FPS, _SIZE)
    for grey in shots:
        writer.write(cv2.cvtColor(cv2.resize(grey, _SIZE), cv2.COLOR_GRAY2BGR))
    writer.release()
    return path


@pytest.fixture()
def analyse(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, weights_file: Path) -> Callable[..., Phase1Result]:
    def run(video: Path, *, lines_seen: bool = True, **kwargs: object) -> Phase1Result:
        keyframes = keyframe_numbers(len(_LOOKS), _FPS, _CFG)
        labels, seen = line_labels(_LOOKS.take(keyframes)), [lines_seen and i not in _ADS for i in keyframes]
        model = FakeLines([image * ok for image, ok in zip(labels, seen, strict=True)])
        monkeypatch.setattr("playreveal.pipeline.match_court.CourtLineModel", lambda *_: model)
        monkeypatch.setattr("playreveal.pipeline.phase1.build_detector", lambda _: SeesEveryone())
        cfg = Phase1Config(model_path=weights_file, output_dir=tmp_path, camera=_CFG, min_track_frames=1, min_players_per_frame=1)
        return Phase1Pipeline(cfg).run(video, **kwargs)  # type: ignore[arg-type]

    return run


def _timeline(result: Phase1Result) -> dict:
    assert result.success and result.timeline_path is not None, result.errors
    return dict(json.loads(result.timeline_path.read_text(encoding="utf-8")))


def _records(result: Phase1Result) -> list[dict]:
    return list(_timeline(result)["records"])


class TestAnalysisWithAMovingCamera:
    def test_everyone_is_where_they_stand_in_every_shot_of_the_court(
        self, video: Path, analyse: Callable[..., Phase1Result]
    ) -> None:
        steps: list[tuple[float, str]] = []
        result = analyse(video, progress_cb=lambda pct, step: steps.append((pct, step)))
        records = _records(result)
        assert result.errors == []

        placed = {i: [r for r in records if r["frame_idx"] == i and r["court_pos"]] for i in range(200)}
        assert not any(placed[i] for i in _ADS) and any(r["frame_idx"] in _ADS for r in records)
        off = [min(np.hypot(r["court_pos"]["x_m"] - x, r["court_pos"]["y_m"] - y) for x, y in _people(i)[:2])
               for i in (*_PLAY, *_BACK) for r in placed[i]]
        assert len(off) > 200 and np.mean(off) < 0.1 and max(off) < 0.25  # and nobody of beyond the sideline

        running = [r["velocity_ms"] for r in records if r["court_pos"] and abs(r["court_pos"]["y_m"] - 6) < 1 and r["velocity_ms"]]
        assert np.median(running) == pytest.approx(5.0, rel=0.1)
        assert max(r["velocity_ms"] or 0.0 for r in records) < 9.0  # nobody sprints from one shot to the next

        report = result.quality_report
        assert report is not None and report.calibration_source is CalibrationSource.AUTOMATIC
        assert report.calibration_validated is True and report.court_frames_ratio == pytest.approx(140 / 160)
        assert report.calibration_score is not None and report.calibration_score > 0.8

        percentages = [pct for pct, _ in steps]
        assert percentages == sorted(percentages)
        assert list(dict.fromkeys(step for _, step in steps)) == [step for step in AnalysisStep if step != "starting"]

    def test_in_a_replay_everyone_is_seen_but_nobody_is_anywhere_regression(
        self, video: Path, analyse: Callable[..., Phase1Result]
    ) -> None:
        """Symptom (#19): a replay is seen by the same camera, so its positions and speeds passed for live play, and
        in two whole matches 10 and 14 minutes of them were counted twice."""
        result = analyse(video)
        timeline, instants = _timeline(result), [frame.timestamp_ms for frame in VideoReader(video).frames()]
        assert timeline["replays"] == [{"first_frame_idx": 160, "last_frame_idx": 199,
                                        "start_ms": instants[160], "end_ms": instants[199]}]
        seen = [r for r in timeline["records"] if r["frame_idx"] in _REPLAY]
        assert len(seen) > 40 and not any(r["court_pos"] or r["velocity_ms"] for r in seen)
        assert not any(p["frame_idx"] in _REPLAY for p in timeline["proximity_records"])
        report = result.quality_report
        assert report is not None and (report.replay_count, report.replay_seconds) == (1, pytest.approx(1.6))
        assert report.total_frames == 200 and report.live_frames == 160

    def test_a_hall_whose_court_is_not_found_is_analysed_without_positions(
        self, video: Path, analyse: Callable[..., Phase1Result]
    ) -> None:
        result = analyse(video, lines_seen=False)
        records = _records(result)
        assert len(records) > 250 and not any(r["court_pos"] for r in records)
        assert any("línea" in e for e in result.errors) and any("posiciones" in e for e in result.errors)
        report = result.quality_report
        assert report is not None and report.calibration_source is None and report.court_frames_ratio == 0.0

    def test_what_was_seen_is_let_go_as_it_becomes_records(
        self, video: Path, analyse: Callable[..., Phase1Result], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Those of a whole match take gigabytes: the two are not held at the same time."""
        seen: list[weakref.ref[TrackFrame]] = []
        left: list[TrackFrame] = []

        def noted(frames: Iterable[TrackFrame]) -> Iterable[TrackFrame]:
            for frame in frames:
                seen.append(weakref.ref(frame))
                yield frame

        def enriched(frames: Iterable[TrackFrame], *rest: object, **settings: object) -> object:
            found = enrich_video(noted(frames), *rest, **settings)  # type: ignore[arg-type]
            left.extend(filter(None, (ref() for ref in seen)))
            return found

        monkeypatch.setattr("playreveal.pipeline.timeline.enrich_video", enriched)
        analyse(video, lines_seen=False)
        assert len(seen) == 200 and left == []

    def test_the_court_marked_by_hand_is_used_when_the_automatic_one_is_not_found(
        self, video: Path, analyse: Callable[..., Phase1Result]
    ) -> None:
        result = analyse(video, lines_seen=False, homography_matrix=np.diag([0.02, 0.02, 1.0]))
        assert all((r["court_pos"] is None) == (r["frame_idx"] in _REPLAY) for r in _records(result))
        report = result.quality_report
        assert report is not None and report.calibration_source is CalibrationSource.MANUAL
        assert report.court_frames_ratio == 1.0 and any("no se mueva" in e for e in result.errors)
