"""Phase 1 pipeline orchestrator.

Single responsibility: wire all components together and run them in order.
Contains NO domain logic — only sequencing and error accumulation.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from pydantic import BaseModel

from playreveal.config import Phase1Config
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.models import HomographyMatrix
from playreveal.detection.factory import build_detector
from playreveal.detection.failures import FailureTally
from playreveal.export.models import GameTimeline
from playreveal.export.team_pictures import write_team_pictures
from playreveal.export.track_exporter import TrackExporter
from playreveal.identification.looks import LookModel
from playreveal.identification.teams import who_is_who
from playreveal.ingestion.video_reader import VideoReader
from playreveal.metrics.quality import QualityReport, VideoQualityAnalyzer
from playreveal.metrics.summary import summarise
from playreveal.pipeline.match_court import find_match_court
from playreveal.pipeline.steps import AnalysisStep
from playreveal.pipeline.timeline import timeline_of
from playreveal.pipeline.watching import everyone_in, watch
from playreveal.pipeline.work import read_table, work_folders, write_table
from playreveal.tracking.tracker import follow_everyone, tracker_config

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]  # percentage and AnalysisStep


def _note_video_shortfall(video: VideoReader, delivered: int, max_ratio: float, errors: list[str]) -> None:
    """Warn when the container delivered fewer frames than it announced (truncated or unreadable video)."""
    missing, announced = video.missing(delivered), video.metadata.total_frames
    if missing > max_ratio * announced:
        errors.append(
            f"Vídeo incompleto o truncado: faltan {missing} fotogramas del contenedor "
            f"({missing / announced:.0%}); la línea temporal cubre solo los {delivered} procesados"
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


def _look_model(cfg: Phase1Config, errors: list[str]) -> LookModel | None:
    """What looks at people, ready; without its weights the analysis goes on, and *errors* says what it will lack."""
    model = LookModel(cfg.looks, cfg.device)
    try:
        model.load()
    except FileNotFoundError as why:
        errors.append(f"No se separan los equipos ni los árbitros: {why}")
        return None
    return model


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
        resume: bool = True,
    ) -> Phase1Result:
        """Analyse a video. The results go to *output_dir*; by default, to a folder of its own named like the video.

        *homography_matrix* is a calibration made by hand, for when the court is not found in the video. With *resume*
        off, what another analysis of the video left done there is done again.
        """
        errors: list[str] = []
        try:
            return self._execute(
                video_path, output_dir or self._config.game_dir(video_path.stem), homography_matrix, resume,
                progress_cb or (lambda _pct, _step: None), errors,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fatal pipeline error for %s", video_path)
            errors.append(str(exc))
            return Phase1Result(success=False, errors=errors)

    def _execute(
        self, video_path: Path, output_dir: Path, homography_matrix: np.ndarray | None, resume: bool,
        _cb: ProgressCallback, errors: list[str],
    ) -> Phase1Result:
        cfg = self._config
        _cb(0.0, AnalysisStep.LOADING_VIDEO)
        video, detector = VideoReader(video_path, target_fps=cfg.target_fps), build_detector(cfg)
        detector.load()  # fail fast on missing weights, before reading any frame
        work = work_folders(output_dir, video_path, cfg)
        if not resume:
            work.clear()

        _cb(2.0, AnalysisStep.CALIBRATING)
        found = find_match_court(
            video, cfg, self._court_by_hand(homography_matrix), errors, work.watching,
            progress_cb=lambda done, total: _cb(2.0 + 6.0 * done / total, AnalysisStep.CALIBRATING))
        parts = watch(
            video, detector, _look_model(cfg, errors), found.camera, cfg, work.watching,
            progress_cb=lambda done, total: _cb(8.0 + 76.0 * min(done / total, 1.0) if total else 8.0, AnalysisStep.DETECTING))
        if _inference_failed(detector.failures, cfg.max_failed_frame_ratio, errors):
            return Phase1Result(success=False, errors=errors)
        instants = np.concatenate([part.instants for part in parts])
        _note_video_shortfall(video, len(instants), cfg.max_missing_frame_ratio, errors)

        court, replays = found.across(parts, video, cfg)
        kept = None if detector.failures.failed else work.tracking / "tracks.parquet"  # nor are the parts where it failed
        people, looks = everyone_in(parts)
        tracks = self._tracks(people, instants, video.effective_fps, kept, _cb)
        _cb(93.0, AnalysisStep.TEAMS)
        who = who_is_who(tracks, looks, court, cfg.teams)
        _cb(94.0, AnalysisStep.SIGNALS)
        timeline = timeline_of(video_path, video.effective_fps, who.tracks, instants, court, replays, cfg, who.teams)
        write_team_pictures(video, who.shown, output_dir)
        result = self._finish(timeline, found.verdict(court, timeline.live_frames), TrackExporter(output_dir=output_dir), _cb, errors)
        work.tidy()
        return result

    def _tracks(
        self, people: pl.DataFrame, instants: np.ndarray, fps: float, file: Path | None, _cb: ProgressCallback
    ) -> pl.DataFrame:
        """Those *people* with a number each (`tables.TRACKS`): what an earlier analysis left in that *file* or what is found now,
        which is left there."""
        tracks = None if file is None else read_table(file)
        if tracks is None:
            tracks = follow_everyone(
                people, instants, tracker_config(self._config, fps),
                progress_cb=lambda done, total: _cb(84.0 + 9.0 * done / total, AnalysisStep.TRACKING))
            if file is not None:
                write_table(file, tracks)
        return tracks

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
