"""Phase 1 pipeline orchestrator.

Single responsibility: wire all components together and run them in order.
Contains NO domain logic — only sequencing and error accumulation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.export.models import EnrichedTrackRecord, GameTimeline, ProximityRecord
from playreveal.export.track_exporter import TrackExporter
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoReader
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.signals.derivator import SignalDerivator
from playreveal.tracking.tracker import MultiObjectTracker, TrackerConfig

logger = logging.getLogger(__name__)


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
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Phase1Result:
        errors: list[str] = []
        try:
            return self._execute(
                video_path, errors,
                homography_matrix=homography_matrix,
                progress_cb=progress_cb,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fatal pipeline error for %s", video_path)
            errors.append(str(exc))
            return Phase1Result(success=False, errors=errors)

    def _execute(
        self,
        video_path: Path,
        errors: list[str],
        homography_matrix: np.ndarray | None = None,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> Phase1Result:
        cfg = self._config
        reader, preprocessor, detector, tracker, derivator, transformer, exporter = (
            self._build_components(video_path, homography_matrix=homography_matrix)
        )
        if transformer is None:
            errors.append("No homography available — skipping court coordinate transform")

        _cb = progress_cb or (lambda _pct, _step: None)
        _cb(5.0, "Cargando vídeo")

        records: list[EnrichedTrackRecord] = []
        proximity_records: list[ProximityRecord] = []
        total_frames = reader.metadata.total_frames

        for frame in reader.frames():
            processed = preprocessor.process(frame)
            batch = detector.detect(processed)
            track_frame = tracker.update(batch)

            for snap in track_frame.snapshots:
                if transformer is not None:
                    court_pos = transformer.track_to_court(snap)
                else:
                    from playreveal.court.models import CourtPoint

                    court_pos = CourtPoint(x_m=0.0, y_m=0.0)

                signal = derivator.update(snap.track_id, frame.index, court_pos)
                records.append(
                    EnrichedTrackRecord(
                        track_id=snap.track_id,
                        frame_idx=snap.frame_idx,
                        timestamp_ms=snap.timestamp_ms,
                        bbox=snap.bbox,
                        court_pos=court_pos,
                        confidence=snap.confidence,
                        track_state=snap.state,
                        detection_class=snap.detection_class,
                        velocity_ms=signal.velocity_ms,
                        acceleration_ms2=signal.acceleration_ms2,
                        heading_deg=signal.heading_deg,
                        is_stationary=signal.is_stationary,
                    )
                )

            if transformer is not None:
                pairs = derivator.proximity_pairs(
                    track_frame, transformer, cfg.proximity_max_distance_m
                )
                for pair in pairs:
                    proximity_records.append(ProximityRecord.from_pair(pair, frame.timestamp_ms))

            if total_frames > 0:
                frame_pct = frame.index / total_frames
                # Scale detection phase to 5–80%
                _cb(5.0 + frame_pct * 75.0, "Detectando y rastreando")

        _cb(82.0, "Calculando señales")

        timeline = GameTimeline(
            video_path=str(video_path),
            processed_at=datetime.now(UTC),
            fps=reader.metadata.fps,
            total_frames=total_frames,
            records=records,
            proximity_records=proximity_records,
        )
        _cb(88.0, "Exportando resultados")
        timeline_path = exporter.export_json(timeline)
        exporter.export_csv(timeline)

        _cb(95.0, "Calculando calidad")
        analyzer = VideoQualityAnalyzer()
        report = analyzer.analyze(timeline, cfg)
        logger.info("Phase1 complete: %s", report.summary())

        _cb(100.0, "Completado")
        return Phase1Result(
            success=True,
            quality_report=report,
            timeline_path=timeline_path,
            errors=errors,
        )

    def _build_components(
        self, video_path: Path, homography_matrix: np.ndarray | None = None
    ) -> tuple[
        VideoReader,
        FramePreprocessor,
        PlayerDetector | RoboflowPlayerDetector,
        MultiObjectTracker,
        SignalDerivator,
        CourtCoordinateTransformer | None,
        TrackExporter,
    ]:
        cfg = self._config
        reader = VideoReader(video_path, target_fps=cfg.target_fps)
        preprocessor = FramePreprocessor(target_size=cfg.target_frame_size)
        detector: PlayerDetector | RoboflowPlayerDetector
        if cfg.roboflow_model_id:
            import os

            api_key = os.getenv("ROBOFLOW_API_KEY", "")
            if not api_key:
                raise RuntimeError(
                    "roboflow_model_id is set but ROBOFLOW_API_KEY env var is missing"
                )
            detector = RoboflowPlayerDetector(
                model_id=cfg.roboflow_model_id,
                api_key=api_key,
                confidence_threshold=cfg.confidence_threshold,
            )
        else:
            detector = PlayerDetector(
                model_path=cfg.model_path,
                confidence_threshold=cfg.confidence_threshold,
                device=cfg.device,
            )
        tracker = MultiObjectTracker(
            TrackerConfig(
                max_age=cfg.tracker_max_age,
                min_hits=cfg.tracker_min_hits,
                iou_threshold=cfg.tracker_iou_threshold,
            )
        )
        derivator = SignalDerivator(
            fps=cfg.target_fps,
            stationary_threshold_ms=cfg.stationary_threshold_ms,
        )
        transformer = self._load_transformer(cfg, homography_matrix=homography_matrix)
        game_dir = cfg.game_dir(video_path.parent.name)
        exporter = TrackExporter(output_dir=game_dir)
        return reader, preprocessor, detector, tracker, derivator, transformer, exporter

    def _load_transformer(
        self, cfg: Phase1Config, homography_matrix: np.ndarray | None = None
    ) -> CourtCoordinateTransformer | None:
        if homography_matrix is not None:
            from playreveal.court.models import HomographyMatrix

            return CourtCoordinateTransformer(HomographyMatrix(matrix=homography_matrix))
        if cfg.homography_points_path is None:
            return None
        try:
            estimator = CourtHomographyEstimator.load(cfg.homography_points_path)
            homography = estimator.estimate()
            return CourtCoordinateTransformer(homography)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load homography: %s", exc)
            return None
