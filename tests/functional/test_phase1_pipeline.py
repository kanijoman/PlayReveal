"""Functional tests for Phase1Pipeline — runs full pipeline with mocked detector."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.pipeline.phase1 import Phase1Pipeline

pytestmark = pytest.mark.functional


def _make_video_file(tmp_path: Path) -> Path:
    """Create a minimal dummy video file using OpenCV."""
    import cv2

    video_path = tmp_path / "videos" / "test_game.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 25.0, (1280, 720))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :] = (34, 139, 34)  # green court

    for _ in range(50):
        writer.write(frame)
    writer.release()
    return video_path


class TestPhase1PipelineEndToEnd:
    def test_pipeline_succeeds_with_empty_detections(self, sample_config, tmp_path) -> None:
        """Pipeline must complete and return success=True even with no detections."""
        video_path = _make_video_file(tmp_path)

        # Mock YOLO to return empty results
        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.success is True
        assert result.quality_report is not None

    def test_pipeline_creates_output_files(self, sample_config, tmp_path) -> None:
        """Pipeline must write timeline .json file to the output directory."""
        video_path = _make_video_file(tmp_path)

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.timeline_path is not None
        assert result.timeline_path.exists()

    def test_pipeline_handles_missing_homography_gracefully(
        self, sample_config, tmp_path
    ) -> None:
        """Without homography_points_path, pipeline still succeeds (court coords = 0,0)."""
        assert sample_config.homography_points_path is None  # default fixture has none

        video_path = _make_video_file(tmp_path)

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.success is True
        # Missing homography should be recorded as a warning, not an error that breaks things
        assert any("homography" in e.lower() for e in result.errors)

    def test_pipeline_returns_failure_on_missing_video(self, sample_config) -> None:
        """A missing video file should return success=False with an error recorded."""
        pipeline = Phase1Pipeline(config=sample_config)
        result = pipeline.run(Path("/nonexistent/path/video.mp4"))
        assert result.success is False
        assert len(result.errors) > 0


class TestOutputFolder:
    @staticmethod
    def _two_videos(tmp_path: Path) -> list[Path]:
        first = _make_video_file(tmp_path)
        second = first.with_name("second_game.mp4")
        second.write_bytes(first.read_bytes())
        return [first, second]

    def test_two_videos_of_a_folder_keep_their_own_results_regression(self, sample_config, tmp_path, yolo_mock) -> None:
        """Symptom (#115): the results went to a folder named like the one of the video, so the second
        video of a folder overwrote the timeline of the first."""
        paths = [Phase1Pipeline(sample_config).run(video).timeline_path for video in self._two_videos(tmp_path)]
        assert paths[0] != paths[1] and all(path.exists() for path in paths)

    def test_the_results_go_where_they_are_asked_for(self, sample_config, tmp_path, yolo_mock) -> None:
        result = Phase1Pipeline(sample_config).run(_make_video_file(tmp_path), output_dir=tmp_path / "game-7")
        assert result.timeline_path == tmp_path / "game-7" / "timeline.json"
        assert (tmp_path / "game-7" / "tracks.csv").exists()


class TestPipelineEffectiveFpsRegression:
    """Regression #23: the pipeline mixed three different frame rates.

    Symptom: with a 25 fps video and target_fps=10 the reader yields every 2nd
    frame (12.5 fps), but the tracker assumed 25, the signal derivator 10 and the
    ball interpolation and timeline 25, so speeds and gaps were wrong.
    Fix: one effective fps (VideoReader.effective_fps) feeds every consumer.
    """

    def test_every_consumer_uses_the_effective_fps(self, sample_config, tmp_path) -> None:
        import supervision as sv

        from playreveal.signals.derivator import SignalDerivator
        from playreveal.tracking import cleaning

        video_path = _make_video_file(tmp_path)  # 50 frames at 25 fps
        cfg = sample_config.model_copy(update={"target_fps": 10.0})

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_model = MagicMock()
        mock_model.predict.return_value = [mock_result]

        with (
            patch("ultralytics.YOLO", return_value=mock_model),
            patch(
                "playreveal.tracking.tracker.sv.ByteTrack", MagicMock(side_effect=sv.ByteTrack)
            ) as byte_track,
            patch.object(
                SignalDerivator, "from_config", MagicMock(side_effect=SignalDerivator.from_config)
            ) as derivator,
            patch.object(
                cleaning,
                "interpolate_ball_positions",
                MagicMock(side_effect=cleaning.interpolate_ball_positions),
            ) as interpolate,
        ):
            # Calibrated: the ball is only interpolated with a homography.
            result = Phase1Pipeline(config=cfg).run(video_path, homography_matrix=np.eye(3))

        assert result.success is True, result.errors
        assert byte_track.call_args.kwargs["frame_rate"] == 12.5
        assert derivator.call_args.kwargs["fps"] == 12.5
        assert interpolate.call_args.kwargs["fps"] == 12.5

        import json

        timeline = json.loads(result.timeline_path.read_text(encoding="utf-8"))
        assert timeline["fps"] == 12.5
        assert timeline["total_frames"] == 25


class TestPipelineMissingWeightsRegression:
    """Regression #24: missing weights made every frame an empty batch.

    Symptom: with models/basketball.pt absent the pipeline returned success=True
    and an empty timeline. Fix: the pipeline loads the detector before reading
    frames and fails with an error that names the weights path.
    """

    def test_pipeline_fails_with_readable_error_when_weights_missing(
        self, sample_config, tmp_path
    ) -> None:
        video_path = _make_video_file(tmp_path)
        cfg = sample_config.model_copy(update={"model_path": tmp_path / "absent.pt"})

        with patch("ultralytics.YOLO", side_effect=FileNotFoundError("absent.pt")):
            result = Phase1Pipeline(config=cfg).run(video_path)

        assert result.success is False
        assert result.timeline_path is None
        assert any("absent.pt" in e for e in result.errors), result.errors


class TestBallDetectionBypassesTracker:
    """Regression: BALL detections were dropped by ByteTrack (min_hits threshold).

    Bug: PlayerDetector emits BALL detections that pass confidence threshold, but
    MultiObjectTracker requires min_hits=3 consecutive frames to activate a track.
    Since the ball appears in isolated frames, its track is never activated and
    ball_visibility_ratio was always 0%.

    Fix: Phase1Pipeline directly injects ball detections from each DetectionBatch
    into the records list without routing them through the tracker.
    """

    def test_ball_detections_reach_timeline_records(self, sample_config, tmp_path) -> None:
        """When the detector finds BALL in a frame, the timeline must contain that BALL record."""
        import numpy as np


        video_path = _make_video_file(tmp_path)

        # Player detection (normal — goes through tracker)
        player_box = MagicMock()
        player_box.xyxy = np.array([[100, 100, 160, 250]], dtype=np.float32)
        player_box.conf = np.array([0.8], dtype=np.float32)
        player_box.cls = np.array([0], dtype=np.float32)  # index 0 → person in COCO

        # Ball detection (should bypass tracker and reach timeline directly)
        ball_box = MagicMock()
        ball_box.xyxy = np.array([[600, 300, 630, 330]], dtype=np.float32)
        ball_box.conf = np.array([0.5], dtype=np.float32)
        ball_box.cls = np.array([32], dtype=np.float32)  # COCO sports ball

        # First call returns one player + one ball; subsequent calls return empty
        mock_result_with_ball = MagicMock()
        mock_result_with_ball.boxes = MagicMock()
        mock_result_with_ball.boxes.__iter__ = MagicMock(
            return_value=iter([player_box, ball_box])
        )
        mock_result_with_ball.boxes.__len__ = MagicMock(return_value=2)

        mock_result_empty = MagicMock()
        mock_result_empty.boxes = None

        call_count = 0

        def predict_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return [mock_result_with_ball]
            return [mock_result_empty]

        mock_model = MagicMock()
        mock_model.predict.side_effect = predict_side_effect
        mock_model.names = {0: "person", 32: "sports ball"}

        with patch("ultralytics.YOLO", return_value=mock_model):
            pipeline = Phase1Pipeline(config=sample_config)
            result = pipeline.run(video_path)

        assert result.success is True
        assert result.quality_report is not None

        # The ball must appear in at least one timeline record
        import json

        timeline_data = json.loads(result.timeline_path.read_text(encoding="utf-8"))
        ball_records = [r for r in timeline_data["records"] if r["detection_class"] == "BALL"]
        assert len(ball_records) >= 1, (
            "Expected ≥1 BALL record in timeline but found 0. "
            "Ball detections are being dropped (likely by tracker min_hits threshold)."
        )


class TestSingleBallRecordPerFrame:
    """Regression #97: the ball reached the timeline twice per frame.

    Symptom: with a steady ball, 2 BALL records per frame (the ByteTrack id and -1), a sure
    false positive in the bench ball metrics. Fix: the tracker ignores BALL; only the injected
    best detection (track_id -1) is stored.
    """

    def test_steady_ball_gives_exactly_one_record_per_frame(self, sample_config, tmp_path) -> None:
        import json

        import numpy as np

        video_path = _make_video_file(tmp_path)

        def _box(xyxy: list[float], conf: float, cls: float) -> MagicMock:
            box = MagicMock()
            box.xyxy = np.array([xyxy], dtype=np.float32)
            box.conf = np.array([conf], dtype=np.float32)
            box.cls = np.array([cls], dtype=np.float32)
            return box

        def predict(*args, **kwargs):
            result = MagicMock()
            boxes = [_box([100, 100, 160, 250], 0.9, 0), _box([600, 300, 630, 330], 0.9, 32)]
            result.boxes = MagicMock()
            result.boxes.__iter__ = MagicMock(return_value=iter(boxes))
            result.boxes.__len__ = MagicMock(return_value=2)
            return [result]

        mock_model = MagicMock()
        mock_model.predict.side_effect = predict
        mock_model.names = {0: "person", 32: "sports ball"}

        with patch("ultralytics.YOLO", return_value=mock_model):
            result = Phase1Pipeline(config=sample_config).run(video_path)

        assert result.success is True
        records = json.loads(result.timeline_path.read_text(encoding="utf-8"))["records"]
        ball = [r for r in records if r["detection_class"] == "BALL"]
        frames = [r["frame_idx"] for r in ball]
        assert len(ball) >= 2
        assert len(frames) == len(set(frames)), "more than one BALL record in a frame"
        assert {r["track_id"] for r in ball} == {-1}


class TestPersistentInferenceFailure:
    """Regression #103: a CUDA error repeated on every frame ended in DONE with an empty timeline.

    Fix: the pipeline counts failed frames, names the first error and fails above
    ``max_failed_frame_ratio``; a few failed frames only leave a warning in ``errors``.
    """

    @staticmethod
    def _run(sample_config, tmp_path, fail_every: int):
        calls = 0

        def predict(*args, **kwargs):
            nonlocal calls
            calls += 1
            if fail_every and calls % fail_every == 0:
                raise RuntimeError("CUDA error: out of memory")
            result = MagicMock()
            result.boxes = None
            return [result]

        model = MagicMock()
        model.predict.side_effect = predict
        model.names = {0: "person", 32: "sports ball"}
        with patch("ultralytics.YOLO", return_value=model):
            return Phase1Pipeline(config=sample_config).run(_make_video_file(tmp_path))

    def test_every_frame_failing_fails_the_analysis_naming_the_error(self, sample_config, tmp_path) -> None:
        result = self._run(sample_config, tmp_path, fail_every=1)
        assert result.success is False
        assert any("CUDA error: out of memory" in e for e in result.errors), result.errors

    def test_a_few_failed_frames_only_warn(self, sample_config, tmp_path) -> None:
        cfg = sample_config.model_copy(update={"max_failed_frame_ratio": 0.5})
        result = self._run(cfg, tmp_path, fail_every=5)
        assert result.success is True
        assert any("CUDA error: out of memory" in e for e in result.errors), result.errors


class TestTruncatedVideoRegression:
    """Regression #109: an interrupted recording produced half a timeline with success=True.

    Symptom: the AVI is cut at 60 % but the timeline said ``total_frames = 100`` and no error
    was reported. Fix: ``total_frames`` is what was processed and a shortfall above
    ``max_missing_frame_ratio`` is reported in ``errors``.
    """

    def _run(self, sample_config, tmp_path, keep: float):
        import json

        from tests.unit.test_video_reader_truncation import make_avi

        mock_result = MagicMock()
        mock_result.boxes = None
        model = MagicMock()
        model.predict.return_value = [mock_result]
        model.names = {0: "person", 32: "sports ball"}
        (tmp_path / "videos").mkdir()
        video = make_avi(tmp_path / "videos" / "game.avi", keep=keep)
        cfg = sample_config.model_copy(update={"target_fps": 25.0})
        with patch("ultralytics.YOLO", return_value=model):
            result = Phase1Pipeline(config=cfg).run(video)
        assert result.success is True, result.errors
        return result, json.loads(result.timeline_path.read_text(encoding="utf-8"))

    def test_cut_video_is_reported_and_counts_what_was_processed(self, sample_config, tmp_path) -> None:
        result, timeline = self._run(sample_config, tmp_path, keep=0.6)
        assert 0 < timeline["total_frames"] < 100
        assert any("truncad" in e.lower() or "incomplet" in e.lower() for e in result.errors), result.errors

    def test_complete_video_has_no_shortfall_warning(self, sample_config, tmp_path) -> None:
        result, timeline = self._run(sample_config, tmp_path, keep=1.0)
        assert timeline["total_frames"] == 100
        assert not any("truncad" in e.lower() or "incomplet" in e.lower() for e in result.errors)


class TestQualityWarningRegression:
    """Regression #106: ``is_acceptable`` was never called, so an analysis that detected nothing
    looked fine. The pipeline now reports it in ``errors`` (a warning: success stays True)."""

    def test_video_with_no_detections_warns_about_quality(self, sample_config, tmp_path) -> None:
        mock_result = MagicMock()
        mock_result.boxes = None
        model = MagicMock()
        model.predict.return_value = [mock_result]
        model.names = {0: "person", 32: "sports ball"}
        with patch("ultralytics.YOLO", return_value=model):
            result = Phase1Pipeline(config=sample_config).run(_make_video_file(tmp_path))
        assert result.success is True
        assert any("calidad" in e.lower() for e in result.errors), result.errors


class TestDetectorInputSizeFromConfig:
    def test_imgsz_comes_from_phase1_config_and_frames_are_original(self, sample_config, tmp_path) -> None:
        mock_result = MagicMock()
        mock_result.boxes = None
        model = MagicMock()
        model.predict.return_value = [mock_result]
        model.names = {0: "person", 32: "sports ball"}
        cfg = sample_config.model_copy(update={"detector_imgsz": 960})
        with patch("ultralytics.YOLO", return_value=model):
            result = Phase1Pipeline(config=cfg).run(_make_video_file(tmp_path))
        assert result.success is True
        args, kwargs = model.predict.call_args
        assert kwargs["imgsz"] == 960
        assert args[0].shape == (720, 1280, 3)  # the video's own size, not a resize
