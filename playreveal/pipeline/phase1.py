"""Phase 1 pipeline orchestrator.

Single responsibility: wire all components together and run them in order.
Contains NO domain logic — only sequencing and error accumulation.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.models import HomographyMatrix
from playreveal.detection.factory import AnyDetector, build_detector
from playreveal.detection.failures import FailureTally
from playreveal.export.models import GameTimeline
from playreveal.export.track_exporter import TrackExporter
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoFrame, VideoReader
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.pipeline.match_court import find_match_court
from playreveal.pipeline.steps import AnalysisStep
from playreveal.signals.derivator import SignalDerivator
from playreveal.signals.enrichment import enrich_video
from playreveal.tracking.cleaning import clean_proximity, clean_records
from playreveal.tracking.models import TrackFrame
from playreveal.tracking.tracker import MultiObjectTracker, TrackerConfig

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
            f"{report.frames_below_min_players} de {report.total_frames} fotogramas con menos de "
            f"{cfg.min_players_per_frame} jugadores, confianza media {report.avg_track_confidence:.2f}, "
            f"perdidos {report.lost_track_ratio:.0%}"
        )


def _inference_failed(failures: FailureTally, max_ratio: float, errors: list[str]) -> bool:
    """Report failed inference frames in *errors*; True when they exceed *max_ratio* (analysis failed)."""
    if not failures.failed:
        return False
    errors.append(failures.message())
    return failures.ratio > max_ratio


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
            reader, cfg, self._load_transformer(cfg, homography_matrix=homography_matrix), errors,
            progress_cb=lambda done, total: _cb(2.0 + 4.0 * done / total, AnalysisStep.CALIBRATING))
        seen: deque[TrackFrame] = deque()
        court = found.watch(self._watch(reader, detector, seen, _cb), reader, cfg)
        _note_video_shortfall(reader, cfg.max_missing_frame_ratio, errors)
        if _inference_failed(detector.failures, cfg.max_failed_frame_ratio, errors):
            return Phase1Result(success=False, errors=errors)

        _cb(82.0, AnalysisStep.SIGNALS)
        turned = (seen.popleft() for _ in range(len(seen)))  # let go one by one: those of a match take gigabytes
        records, proximity = enrich_video(
            turned, court, SignalDerivator.from_config(cfg, fps=reader.effective_fps), cfg.proximity_max_distance_m)
        records = clean_records(records, fps=reader.effective_fps, cfg=cfg, stretches=court.stretches)
        timeline = GameTimeline(
            video_path=str(video_path),
            processed_at=datetime.now(UTC),
            fps=reader.effective_fps,
            total_frames=reader.frames_delivered,  # what was processed, not what the container announced
            records=records,
            proximity_records=clean_proximity(proximity, records),
        )
        verdict = found.verdict(court, timeline.total_frames)
        return self._finish(timeline, verdict, TrackExporter(output_dir=output_dir), _cb, errors)

    def _watch(
        self, reader: VideoReader, detector: AnyDetector, seen: deque[TrackFrame], _cb: ProgressCallback
    ) -> Iterator[VideoFrame]:
        """The frames of the video, each once everyone in it has been found, followed and added to *seen*."""
        cfg = self._config
        # Frame indices count the resampled stream: every fps-dependent consumer
        # must use the effective fps and frame count, never the source ones.
        fps, total_frames = reader.effective_fps, reader.effective_total_frames
        preprocessor = FramePreprocessor(target_size=cfg.target_frame_size)
        tracker = MultiObjectTracker(TrackerConfig(
            max_age=cfg.tracker_max_age, min_hits=cfg.tracker_min_hits,
            matching_threshold=cfg.tracker_matching_threshold,
            track_activation_threshold=cfg.track_activation_threshold, frame_rate=fps,
        ))
        for frame in reader.frames():
            batch = detector.detect(preprocessor.process(frame))
            seen.append(tracker.update(batch).with_ball(batch.ball()))
            if total_frames > 0:
                _cb(10.0 + 70.0 * frame.index / total_frames, AnalysisStep.DETECTING)
            yield frame

    def _finish(
        self, timeline: GameTimeline, calibration: dict[str, object], exporter: TrackExporter, _cb: ProgressCallback,
        errors: list[str],
    ) -> Phase1Result:
        """Write the timeline and judge it; *calibration* is what the report has to say of it."""
        _cb(88.0, AnalysisStep.EXPORTING)
        timeline_path = exporter.export_json(timeline)
        exporter.export_csv(timeline)

        _cb(95.0, AnalysisStep.QUALITY)
        report = VideoQualityAnalyzer().analyze(timeline, self._config).model_copy(update=calibration)
        logger.info("Phase1 complete: %s", report.summary())
        _note_low_quality(report, self._config, errors)

        _cb(100.0, AnalysisStep.DONE)
        return Phase1Result(success=True, quality_report=report, timeline_path=timeline_path, errors=errors)

    def _load_transformer(
        self, cfg: Phase1Config, homography_matrix: np.ndarray | None = None
    ) -> CourtCoordinateTransformer | None:
        if homography_matrix is not None:
            return CourtCoordinateTransformer(HomographyMatrix(matrix=homography_matrix))
        if cfg.homography_points_path is None:
            return None
        try:
            estimator = CourtHomographyEstimator.load(cfg.homography_points_path, cfg.calibration)
            return CourtCoordinateTransformer(estimator.estimate())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load homography: %s", exc)
            return None
