"""Phase 1 pipeline orchestrator.

Single responsibility: wire all components together and run them in order.
Contains NO domain logic — only sequencing and error accumulation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.models import HomographyMatrix
from playreveal.detection.detector import Detector
from playreveal.detection.factory import build_detector
from playreveal.detection.failures import FailureTally
from playreveal.export.models import GameTimeline
from playreveal.export.track_exporter import TrackExporter
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoFrame, VideoReader
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.metrics.summary import summarise
from playreveal.pipeline.match_court import find_match_court
from playreveal.pipeline.steps import AnalysisStep
from playreveal.pipeline.timeline import timeline_of
from playreveal.tables import detections_of
from playreveal.tracking.tracker import TrackerConfig, follow_everyone
from playreveal.utils.iteration import in_batches

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]  # percentage and AnalysisStep


def _note_video_shortfall(reader: VideoReader, max_ratio: float, errors: list[str]) -> None:
    """Warn when the container delivered fewer frames than it announced (truncated or unreadable video)."""
    if reader.missing_ratio > max_ratio:
        errors.append(
            f"Vídeo incompleto o truncado: faltan {reader.missing_source_frames} fotogramas del contenedor "
            f"({reader.missing_ratio:.0%}); la línea temporal cubre solo los {reader.frames_delivered} procesados"
        )


def _note_low_quality(report: QualityReport, cfg: Phase1Config, errors: list[str]) -> None:
    """Warn (the analysis still succeeds) when the report misses the acceptance thresholds."""
    if not report.is_acceptable(cfg):
        errors.append(
            "Calidad del análisis por debajo del umbral aceptable: "
            f"{report.frames_below_min_players} de {report.live_frames} fotogramas con menos de "
            f"{cfg.min_players_per_frame} jugadores, confianza media {report.avg_track_confidence:.2f}, "
            f"perdidos {report.lost_track_ratio:.0%}"
        )


def _inference_failed(failures: FailureTally, max_ratio: float, errors: list[str]) -> bool:
    """Report failed inference frames in *errors*; True when they exceed *max_ratio* (analysis failed)."""
    if not failures.failed:
        return False
    errors.append(failures.message())
    return failures.ratio > max_ratio


def _tracker(cfg: Phase1Config, fps: float) -> TrackerConfig:
    return TrackerConfig(
        max_age=cfg.tracker_max_age, min_hits=cfg.tracker_min_hits, matching_threshold=cfg.tracker_matching_threshold,
        track_activation_threshold=cfg.track_activation_threshold, frame_rate=fps,
    )


class Phase1Result(BaseModel):
    success: bool
    quality_report: QualityReport | None = None
    timeline_path: Path | None = None
    errors: list[str] = []

    model_config = {"arbitrary_types_allowed": True}


class Phase1Pipeline:
    """Runs the full Phase 1 processing for a single video file."""

    def __init__(self, config: Phase1Config) -> None:
        self._config = config

    def run(
        self,
        video_path: Path,
        homography_matrix: np.ndarray | None = None,
        progress_cb: ProgressCallback | None = None,
        output_dir: Path | None = None,
    ) -> Phase1Result:
        """Analyse a video. The results go to *output_dir*; by default, to a folder of its own named like the video.

        *homography_matrix* is a calibration made by hand, for when the court is not found in the video.
        """
        errors: list[str] = []
        try:
            return self._execute(
                video_path, output_dir or self._config.game_dir(video_path.stem), homography_matrix,
                progress_cb or (lambda _pct, _step: None), errors,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fatal pipeline error for %s", video_path)
            errors.append(str(exc))
            return Phase1Result(success=False, errors=errors)

    def _execute(
        self, video_path: Path, output_dir: Path, homography_matrix: np.ndarray | None,
        _cb: ProgressCallback, errors: list[str],
    ) -> Phase1Result:
        cfg = self._config
        _cb(0.0, AnalysisStep.LOADING_VIDEO)
        reader = VideoReader(video_path, target_fps=cfg.target_fps)
        detector = build_detector(cfg)
        detector.load()  # fail fast on missing weights, before reading any frame

        _cb(2.0, AnalysisStep.CALIBRATING)
        found = find_match_court(
            reader, cfg, self._court_by_hand(homography_matrix), errors,
            progress_cb=lambda done, total: _cb(2.0 + 6.0 * done / total, AnalysisStep.CALIBRATING))
        seen: list[pl.DataFrame] = [detections_of([])]
        instants: list[float] = []
        court, replays = found.watch(self._watch(reader, detector, seen, instants, _cb), reader, cfg)
        _note_video_shortfall(reader, cfg.max_missing_frame_ratio, errors)
        if _inference_failed(detector.failures, cfg.max_failed_frame_ratio, errors):
            return Phase1Result(success=False, errors=errors)

        # Frame indices count the resampled stream: every fps-dependent consumer must use the effective fps, never that of
        # the source.
        fps, moments = reader.effective_fps, np.array(instants)
        tracks = follow_everyone(
            pl.concat(seen), moments, _tracker(cfg, fps),
            progress_cb=lambda done, total: _cb(84.0 + 10.0 * done / total, AnalysisStep.TRACKING))
        _cb(94.0, AnalysisStep.SIGNALS)
        timeline = timeline_of(video_path, fps, tracks, moments, court, replays, cfg)
        return self._finish(timeline, found.verdict(court, timeline.live_frames), TrackExporter(output_dir=output_dir), _cb, errors)

    def _watch(
        self, reader: VideoReader, detector: Detector, seen: list[pl.DataFrame], instants: list[float], _cb: ProgressCallback
    ) -> Iterator[VideoFrame]:
        """The frames of the video, each once what there is in it has been found and added to *seen*, and its instant to
        *instants*."""
        preprocessor, total = FramePreprocessor(target_size=self._config.target_frame_size), reader.effective_total_frames
        for frames in in_batches(reader.frames(), self._config.detection_batch_size):
            seen.append(detections_of(detector.detect_batch([preprocessor.process(frame) for frame in frames])))
            instants += [frame.timestamp_ms for frame in frames]
            if total > 0:
                _cb(8.0 + 76.0 * min(frames[-1].index / total, 1.0), AnalysisStep.DETECTING)
            yield from frames

    def _finish(
        self, timeline: GameTimeline, calibration: dict[str, object], exporter: TrackExporter, _cb: ProgressCallback,
        errors: list[str],
    ) -> Phase1Result:
        """Write the timeline and judge it; *calibration* is what the report has to say of it."""
        _cb(96.0, AnalysisStep.EXPORTING)
        timeline_path = exporter.export_timeline(timeline)
        exporter.export_csv(timeline)
        exporter.export_summary(summarise(timeline, self._config.proximity_max_gap_s))

        _cb(99.0, AnalysisStep.QUALITY)
        report = VideoQualityAnalyzer().analyze(timeline, self._config).model_copy(update=calibration)
        logger.info("Phase1 complete: %s", report.summary())
        _note_low_quality(report, self._config, errors)

        _cb(100.0, AnalysisStep.DONE)
        return Phase1Result(success=True, quality_report=report, timeline_path=timeline_path, errors=errors)

    def _court_by_hand(self, matrix: np.ndarray | None) -> HomographyMatrix | None:
        """The calibration made by hand: the one given or that of the points of a file, if there is one."""
        if matrix is not None:
            return HomographyMatrix(matrix=matrix)
        points = self._config.homography_points_path
        if points is None:
            return None
        try:
            return CourtHomographyEstimator.load(points, self._config.calibration).estimate()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load homography: %s", exc)
            return None
