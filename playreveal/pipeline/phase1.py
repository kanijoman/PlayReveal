"""Phase 1 pipeline orchestrator.

Single responsibility: wire all components together and run them in order.
Contains NO domain logic — only sequencing and error accumulation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from playreveal.config import Phase1Config, seconds_to_frames
from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.models import CourtPoint
from playreveal.detection.detector import PlayerDetector, RoboflowPlayerDetector
from playreveal.detection.failures import FailureTally
from playreveal.detection.models import BoundingBox, DetectionBatch, DetectionClass
from playreveal.export.models import EnrichedTrackRecord, GameTimeline, ProximityRecord
from playreveal.export.track_exporter import TrackExporter
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoFrame, VideoReader
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.pipeline.steps import AnalysisStep
from playreveal.signals.derivator import SignalDerivator
from playreveal.tracking.ball_state import resolve_ball_contact
from playreveal.tracking.models import TrackFrame, TrackState
from playreveal.tracking.play_filter import filter_in_play
from playreveal.tracking.tracker import MultiObjectTracker, TrackerConfig

logger = logging.getLogger(__name__)

# Sentinel track_id reserved for direct ball injection (bypasses ByteTrack).
_BALL_TRACK_ID: int = -1


def interpolate_ball_positions(
    records: list[EnrichedTrackRecord],
    fps: float,
    max_velocity_m_per_s: float = 20.0,
    max_gap_frames: int = 60,
) -> list[EnrichedTrackRecord]:
    """Return *records* extended with synthetic BALL entries for frames between detections.

    For each consecutive pair of real BALL detections the gap is filled with
    linearly-interpolated court positions and boxes (marked ``interpolated``), provided:
      • the gap is ≤ *max_gap_frames*
      • the implied velocity is ≤ *max_velocity_m_per_s*
      • neither end is a ball in flight

    Court positions only mean something with a calibration: callers skip uncalibrated videos.
    The function is pure — it never mutates the input list.
    """
    import math

    ball_records = sorted(
        (r for r in records if r.detection_class == DetectionClass.BALL and not r.interpolated),
        key=lambda r: r.frame_idx,
    )
    if len(ball_records) < 2:
        return records

    frames_with_records = {r.frame_idx for r in records}
    existing_ball_frames = {r.frame_idx for r in records if r.detection_class == DetectionClass.BALL}
    synthetic: list[EnrichedTrackRecord] = []
    for anchor, next_det in zip(ball_records, ball_records[1:], strict=False):
        gap = next_det.frame_idx - anchor.frame_idx
        if gap > max_gap_frames or anchor.ball_in_flight or next_det.ball_in_flight:
            continue  # no floor position in the air: nothing to interpolate on the floor plane
        dist_m = math.hypot(
            next_det.court_pos.x_m - anchor.court_pos.x_m,
            next_det.court_pos.y_m - anchor.court_pos.y_m,
        )
        dt_s = gap / fps
        if dt_s > 0 and dist_m / dt_s > max_velocity_m_per_s:
            continue
        for fi in range(anchor.frame_idx + 1, next_det.frame_idx):
            if fi not in frames_with_records or fi in existing_ball_frames:
                continue
            synthetic.append(_interpolated_ball(anchor, next_det, fi, fps, speed=dist_m / dt_s if dt_s > 0 else 0.0))

    return records + synthetic


def _interpolated_ball(
    anchor: EnrichedTrackRecord, nxt: EnrichedTrackRecord, frame_idx: int, fps: float, *, speed: float
) -> EnrichedTrackRecord:
    """The ball at *frame_idx*, linearly between two detections (court position and box)."""
    t = (frame_idx - anchor.frame_idx) / (nxt.frame_idx - anchor.frame_idx)

    def lerp(a: float, b: float) -> float:
        return a + (b - a) * t

    a, b = anchor.bbox, nxt.bbox
    return EnrichedTrackRecord(
        track_id=anchor.track_id,
        frame_idx=frame_idx,
        timestamp_ms=frame_idx * (1000.0 / fps),
        bbox=BoundingBox(
            x_min=lerp(a.x_min, b.x_min), y_min=lerp(a.y_min, b.y_min),
            x_max=lerp(a.x_max, b.x_max), y_max=lerp(a.y_max, b.y_max),
        ),
        court_pos=CourtPoint(
            x_m=lerp(anchor.court_pos.x_m, nxt.court_pos.x_m),
            y_m=lerp(anchor.court_pos.y_m, nxt.court_pos.y_m),
        ),
        confidence=0.5,
        track_state=TrackState.CONFIRMED,
        detection_class=DetectionClass.BALL,
        velocity_ms=speed,
        acceleration_ms2=0.0,
        heading_deg=0.0,
        is_stationary=False,
        is_in_court=True,
        interpolated=True,
    )


def _compute_is_in_court(court_pos: CourtPoint, has_homography: bool) -> bool:
    """Return True if *court_pos* lies within FIBA court bounds, or if no
    homography is available (so all records default to in-court)."""
    from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M

    if not has_homography:
        return True
    return (
        0.0 <= court_pos.x_m <= COURT_LENGTH_M
        and 0.0 <= court_pos.y_m <= COURT_WIDTH_M
    )


def filter_short_tracks(
    records: list[EnrichedTrackRecord], min_track_frames: int
) -> list[EnrichedTrackRecord]:
    """Return *records* with tracks appearing fewer than *min_track_frames*
    times removed. Pure function — the input list is never mutated."""
    if min_track_frames <= 0:
        return records
    from collections import Counter

    counts: Counter[int] = Counter(r.track_id for r in records)
    keep = {tid for tid, n in counts.items() if n >= min_track_frames}
    return [r for r in records if r.track_id in keep]


_NO_COURT_POS = CourtPoint(x_m=0.0, y_m=0.0)  # placeholder when the video has no homography


def _snapshot_records(
    track_frame: TrackFrame,
    court_positions: Mapping[int, CourtPoint],
    derivator: SignalDerivator,
    frame_idx: int,
    *,
    calibrated: bool,
) -> list[EnrichedTrackRecord]:
    """One enriched record per tracked person of the frame (positions already projected)."""
    records: list[EnrichedTrackRecord] = []
    for snap in track_frame.snapshots:
        court_pos = court_positions.get(snap.track_id, _NO_COURT_POS)
        signal = derivator.update(snap.track_id, frame_idx, court_pos)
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
                is_in_court=_compute_is_in_court(court_pos, has_homography=calibrated),
            )
        )
    return records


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


def _ball_record(
    batch: DetectionBatch,
    frame: VideoFrame,
    derivator: SignalDerivator,
    transformer: CourtCoordinateTransformer | None,
) -> EnrichedTrackRecord | None:
    """The only BALL record of a frame: the highest-confidence ball detection, track id -1.

    The tracker ignores BALL (one tiny instance, single-frame hits), so it is injected here.
    """
    ball_dets = [d for d in batch.detections if d.detection_class == DetectionClass.BALL]
    if not ball_dets:
        return None
    best = max(ball_dets, key=lambda d: d.confidence)
    court_pos = transformer.bbox_to_court(best.bbox) if transformer is not None else _NO_COURT_POS
    in_court = _compute_is_in_court(court_pos, has_homography=transformer is not None)
    signal = derivator.update(_BALL_TRACK_ID, frame.index, court_pos)
    return EnrichedTrackRecord(
        track_id=_BALL_TRACK_ID,
        frame_idx=frame.index,
        timestamp_ms=frame.timestamp_ms,
        bbox=best.bbox,
        court_pos=court_pos,
        confidence=best.confidence,
        track_state=TrackState.CONFIRMED,
        detection_class=DetectionClass.BALL,
        velocity_ms=signal.velocity_ms,
        acceleration_ms2=signal.acceleration_ms2,
        heading_deg=signal.heading_deg,
        is_stationary=signal.is_stationary,
        is_in_court=in_court,
    )


class Phase1Result(BaseModel):
    success: bool
    quality_report: QualityReport | None = None
    timeline_path: Path | None = None
    errors: list[str] = []

    model_config = {"arbitrary_types_allowed": True}


def clean_records(
    records: list[EnrichedTrackRecord], *, fps: float, cfg: Phase1Config, calibrated: bool
) -> list[EnrichedTrackRecord]:
    """Fill ball gaps, drop short tracks and, with a calibration, people out of play."""
    if calibrated:  # ball in hand vs in flight needs court positions (#36)
        records = resolve_ball_contact(records, fps=fps, config=cfg.ball_contact,
                                       stationary_threshold_ms=cfg.stationary_threshold_ms)
    if calibrated:  # without homography every court_pos is (0, 0): the speed check means nothing
        records = interpolate_ball_positions(
            records, fps=fps, max_velocity_m_per_s=cfg.ball_interp_max_speed_ms,
            max_gap_frames=seconds_to_frames(cfg.ball_interp_max_gap_s, fps),
        )
    records = filter_short_tracks(records, min_track_frames=cfg.min_track_frames)
    if calibrated and cfg.drop_out_of_play:  # court positions only mean something calibrated
        records = filter_in_play(records, fps=fps, config=cfg.play_filter)
    return records


def clean_proximity(
    pairs: list[ProximityRecord], records: list[EnrichedTrackRecord]
) -> list[ProximityRecord]:
    """Proximity pairs whose two tracks both still have a record on that frame."""
    present = {(r.track_id, r.frame_idx) for r in records}
    return [p for p in pairs
            if (p.track_id_a, p.frame_idx) in present and (p.track_id_b, p.frame_idx) in present]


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
        _cb(5.0, AnalysisStep.LOADING_VIDEO)

        records: list[EnrichedTrackRecord] = []
        proximity_records: list[ProximityRecord] = []
        # Frame indices count the resampled stream: every fps-dependent consumer
        # must use the effective fps and frame count, never the source ones.
        fps = reader.effective_fps
        total_frames = reader.effective_total_frames

        for frame in reader.frames():
            processed = preprocessor.process(frame)
            batch = detector.detect(processed)
            track_frame = tracker.update(batch)

            # One vectorised projection per frame, shared by the signals and the proximity pairs.
            court_positions = (
                transformer.tracks_to_court(track_frame.snapshots) if transformer is not None else {}
            )
            records.extend(
                _snapshot_records(track_frame, court_positions, derivator, frame.index,
                                  calibrated=transformer is not None)
            )

            ball_record = _ball_record(batch, frame, derivator, transformer)
            if ball_record is not None:
                records.append(ball_record)

            if transformer is not None:
                pairs = derivator.proximity_pairs(
                    track_frame, court_positions, cfg.proximity_max_distance_m
                )
                for pair in pairs:
                    proximity_records.append(ProximityRecord.from_pair(pair, frame.timestamp_ms))

            if total_frames > 0:
                frame_pct = frame.index / total_frames
                # Scale detection phase to 5–80%
                _cb(5.0 + frame_pct * 75.0, AnalysisStep.DETECTING)

        total_frames = reader.frames_delivered  # what was processed, not what the container announced
        _note_video_shortfall(reader, cfg.max_missing_frame_ratio, errors)
        if _inference_failed(detector.failures, cfg.max_failed_frame_ratio, errors):
            return Phase1Result(success=False, errors=errors)

        _cb(82.0, AnalysisStep.SIGNALS)

        records = clean_records(records, fps=fps, cfg=cfg, calibrated=transformer is not None)

        timeline = GameTimeline(
            video_path=str(video_path),
            processed_at=datetime.now(UTC),
            fps=fps,
            total_frames=total_frames,
            records=records,
            proximity_records=clean_proximity(proximity_records, records),
        )
        _cb(88.0, AnalysisStep.EXPORTING)
        timeline_path = exporter.export_json(timeline)
        exporter.export_csv(timeline)

        _cb(95.0, AnalysisStep.QUALITY)
        analyzer = VideoQualityAnalyzer()
        report = analyzer.analyze(timeline, cfg)
        logger.info("Phase1 complete: %s", report.summary())
        _note_low_quality(report, cfg, errors)

        _cb(100.0, AnalysisStep.DONE)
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
                ball_model_path=cfg.ball_model_path,
                imgsz=cfg.detector_imgsz,
            )
        detector.load()  # fail fast on missing weights, before reading any frame
        tracker = MultiObjectTracker(
            TrackerConfig(
                max_age=cfg.tracker_max_age,
                min_hits=cfg.tracker_min_hits,
                matching_threshold=cfg.tracker_matching_threshold,
                track_activation_threshold=cfg.track_activation_threshold,
                frame_rate=reader.effective_fps,
            )
        )
        derivator = SignalDerivator.from_config(cfg, fps=reader.effective_fps)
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
            estimator = CourtHomographyEstimator.load(cfg.homography_points_path, cfg.calibration)
            homography = estimator.estimate()
            return CourtCoordinateTransformer(homography)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load homography: %s", exc)
            return None
