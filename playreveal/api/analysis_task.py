"""The analysis of a game in the background (POST /analysis/start): it runs the pipeline and leaves on the game how it went.

One at a time: two at once would not fit in the GPU, and each would take twice as long. Those that wait for their turn say so
(`AnalysisStep.QUEUED`).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy import func, update
from sqlalchemy.orm import Session

from playreveal.api.analysis_progress import AnalysisProgress
from playreveal.api.game_match import propose_home
from playreveal.api.transitions import hold
from playreveal.config import Phase1Config
from playreveal.db import session as database
from playreveal.db.models import GameSession, GameStatus
from playreveal.metrics.summary import summary_of
from playreveal.pipeline.steps import AnalysisStep

if TYPE_CHECKING:  # heavy imports, only for the annotations
    import numpy as np

    from playreveal.metrics.quality import QualityReport
    from playreveal.pipeline.phase1 import Phase1Result

logger = logging.getLogger(__name__)

_TURN = threading.Lock()  # of the analysis that is running


def run_analysis(game_id: str, cfg: Phase1Config) -> None:
    """Analyse a game that the request already moved to ANALYZING, when it is its turn. It never stays so."""
    if not _TURN.acquire(blocking=False):
        _note(game_id, analysis_current_step=AnalysisStep.QUEUED.value)
        _TURN.acquire()
        _note(game_id, analysis_current_step=AnalysisStep.STARTING.value, analysis_started_at=func.now())
    try:
        with database.SessionLocal() as session:
            game = session.get(GameSession, game_id)
            if game is not None:
                _analyse(session, game, cfg)
    finally:
        _TURN.release()


def _note(game_id: str, **values: object) -> None:
    with database.SessionLocal() as session:
        session.execute(update(GameSession).where(GameSession.id == game_id).values(**values))
        session.commit()


def _analyse(session: Session, game: GameSession, cfg: Phase1Config) -> None:
    from playreveal.pipeline.phase1 import Phase1Pipeline  # noqa: PLC0415 (lazy, heavy)

    game_id = game.id
    try:
        result = Phase1Pipeline(cfg).run(
            Path(game.video_path), homography_matrix=_court_by_hand(game), progress_cb=AnalysisProgress(game_id),
            output_dir=cfg.game_dir(game_id))
        _store_result(session, game, result, cfg)
    except Exception as exc:  # noqa: BLE001 - neither a crash nor a report that cannot be written leaves it ANALYZING
        logger.exception("Analysis of game %s failed", game_id)
        session.rollback()
        _mark_failed(session, game_id, exc)


def _court_by_hand(game: GameSession) -> np.ndarray | None:
    """The calibration made of the points marked by hand, if there is one that can be read."""
    import numpy as np  # noqa: PLC0415 (lazy)

    points = game.control_point_set
    if points is None or not points.homography_matrix_json:
        return None
    try:
        return np.array(json.loads(points.homography_matrix_json), dtype=np.float64)
    except (ValueError, TypeError):
        logger.warning("The calibration of game %s cannot be read", game.id)
        return None


def _mark_failed(session: Session, game_id: str, exc: Exception) -> None:
    game = session.get(GameSession, game_id)
    if game is not None:
        game.status = GameStatus.FAILED
        game.analysis_errors = json.dumps([f"{type(exc).__name__}: {exc}"])
        session.commit()


def _with_verdict(report: QualityReport, game: GameSession) -> QualityReport:
    """The report, which only knows if the calibration is verified when it does not come from the points of the game."""
    from playreveal.metrics.quality import CalibrationSource  # noqa: PLC0415 (lazy)

    if report.calibration_source != CalibrationSource.MANUAL or game.control_point_set is None:
        return report
    return report.model_copy(update={"calibration_validated": game.control_point_set.validated})


def _store_result(session: Session, game: GameSession, result: Phase1Result, cfg: Phase1Config) -> None:
    """Write the outcome of the pipeline (and its quality report) on the game in one commit."""
    hold(session, game)  # its match may have been chosen while it was analysed, or be changing right now
    if result.success and result.timeline_path is not None:
        game.status = GameStatus.DONE
        game.timeline_path = str(result.timeline_path)
        if result.quality_report is not None:
            path = cfg.game_dir(game.id) / "quality_report.json"
            path.write_text(_with_verdict(result.quality_report, game).model_dump_json(indent=2), encoding="utf-8")
            game.quality_report_path = str(path)
        if game.official_match is not None:
            propose_home(game, summary_of(result.timeline_path).teams, cfg)
    else:
        game.status = GameStatus.FAILED
    game.analysis_progress_pct = 100.0
    game.analysis_errors = json.dumps(result.errors)
    session.commit()
