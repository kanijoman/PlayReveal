"""Router: analysis pipeline control."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.schemas import (
    AnalysisStatusResponse,
    ProximityPageResponse,
    ProximityStretchResponse,
    TrackPageResponse,
    TrackSummaryResponse,
)
from playreveal.api.transitions import Action, claim
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus
from playreveal.export.models import TimelineSummary
from playreveal.metrics.summary import summary_of
from playreveal.pipeline.steps import AnalysisStep

if TYPE_CHECKING:  # heavy imports, only for the annotations
    from playreveal.metrics.quality import QualityReport
    from playreveal.pipeline.phase1 import Phase1Result

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/games/{game_id}/analysis", tags=["analysis"])


def _get_game_or_404(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _run_pipeline_task(game_id: str, cfg: Phase1Config) -> None:
    """Background task: execute Phase1Pipeline and update game status."""
    import json as _json

    import numpy as np

    from playreveal.db.session import SessionLocal
    from playreveal.pipeline.phase1 import Phase1Pipeline

    # Throttle DB writes: only commit another step, or when pct changes by ≥ 5 points
    last_committed: tuple[float, str] = (0.0, "")

    def _progress_cb(pct: float, step: str) -> None:
        nonlocal last_committed
        if step == last_committed[1] and pct - last_committed[0] < 5.0:
            return
        last_committed = (pct, step)
        with SessionLocal() as _s:
            _g = _s.get(GameSession, game_id)
            if _g is not None:
                _g.analysis_progress_pct = pct
                _g.analysis_current_step = step
                _s.commit()

    with SessionLocal() as session:
        game = session.get(GameSession, game_id)
        if game is None:
            return

        # Load homography from the game's ControlPointSet if available.
        homography_matrix: np.ndarray | None = None
        if game.control_point_set is not None and game.control_point_set.homography_matrix_json:
            try:
                homography_matrix = np.array(
                    _json.loads(game.control_point_set.homography_matrix_json), dtype=np.float64
                )
            except Exception:  # noqa: BLE001
                homography_matrix = None

        # The request already moved the game to ANALYZING (see start_analysis).
        pipeline = Phase1Pipeline(cfg)
        try:
            result = pipeline.run(
                Path(game.video_path),
                homography_matrix=homography_matrix,
                progress_cb=_progress_cb,
                output_dir=cfg.game_dir(game_id),
            )
        except Exception as exc:  # noqa: BLE001 - a crash must not leave the game ANALYZING for ever
            logger.exception("Analysis of game %s crashed", game_id)
            _mark_failed(session, game_id, exc)
            return

        try:
            _store_result(session, game, result, cfg)
        except Exception as exc:  # noqa: BLE001 - e.g. the report cannot be written
            logger.exception("Storing the result of game %s failed", game_id)
            session.rollback()
            _mark_failed(session, game_id, exc)


def _mark_failed(session: Session, game_id: str, exc: Exception) -> None:
    """End the analysis as FAILED with the reason (the game never stays ANALYZING)."""
    game = session.get(GameSession, game_id)
    if game is not None:
        game.status = GameStatus.FAILED
        game.analysis_errors = json.dumps([f"{type(exc).__name__}: {exc}"])
        session.commit()


def _with_verdict(report: QualityReport, game: GameSession) -> QualityReport:
    """The report, which only knows if the calibration is verified when it does not come from the points of the game."""
    from playreveal.metrics.quality import CalibrationSource

    if report.calibration_source != CalibrationSource.MANUAL or game.control_point_set is None:
        return report
    return report.model_copy(update={"calibration_validated": game.control_point_set.validated})


def _store_result(session: Session, game: GameSession, result: Phase1Result, cfg: Phase1Config) -> None:
    """Write the outcome of the pipeline (and its quality report) on the game in one commit."""
    if result.success and result.timeline_path is not None:
        game.status = GameStatus.DONE
        game.timeline_path = str(result.timeline_path)
        if result.quality_report is not None:
            report = _with_verdict(result.quality_report, game)
            qr_path = cfg.game_dir(game.id) / "quality_report.json"
            qr_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            game.quality_report_path = str(qr_path)
    else:
        game.status = GameStatus.FAILED

    game.analysis_progress_pct = 100.0
    game.analysis_errors = json.dumps(result.errors)
    session.commit()


@router.post("/start", status_code=status.HTTP_202_ACCEPTED)
def start_analysis(
    game_id: str,
    background_tasks: BackgroundTasks,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> dict[str, str]:
    _get_game_or_404(game_id, session)
    # The claim is the check: from READY (or FAILED, a retry) it moves the game to ANALYZING in
    # this request, so a second start (another tab) is a 409 instead of a second pipeline.
    claim(
        session, game_id, Action.START_ANALYSIS, GameStatus.ANALYZING,
        analysis_progress_pct=0.0, analysis_current_step=AnalysisStep.STARTING.value, analysis_errors="[]",
    )
    session.commit()
    background_tasks.add_task(_run_pipeline_task, game_id, cfg)
    return {"message": "Analysis started"}


@router.get("/status", response_model=AnalysisStatusResponse)
def get_analysis_status(
    game_id: str, session: Session = Depends(db_session)
) -> AnalysisStatusResponse:
    game = _get_game_or_404(game_id, session)
    try:
        errors: list[str] = json.loads(game.analysis_errors or "[]")
    except (json.JSONDecodeError, TypeError):
        errors = []
    return AnalysisStatusResponse(
        status=game.status,
        progress_pct=game.analysis_progress_pct,
        current_step=game.analysis_current_step,
        errors=errors,
    )


def _summary(
    game_id: str, session: Session = Depends(db_session), cfg: Phase1Config = Depends(config)
) -> TimelineSummary:
    """What the report lists of the analysis of a game."""
    game = _get_game_or_404(game_id, session)
    if game.timeline_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not yet available")
    try:
        return summary_of(Path(game.timeline_path), cfg.proximity_max_gap_s)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report file not found on disk") from exc
    except ValueError as exc:  # cut short, or written by a version whose timeline was another
        logger.exception("The analysis of game %s cannot be read", game_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The analysis cannot be read: its files are incomplete or from another version",
        ) from exc


# A page of a list: those of a match have tens of thousands of rows.
_Offset = Annotated[int, Query(ge=0)]
_Limit = Annotated[int, Query(ge=1, le=200)]


@router.get("/tracks", response_model=TrackPageResponse)
def get_tracks(offset: _Offset = 0, limit: _Limit = 50, summary: TimelineSummary = Depends(_summary)) -> TrackPageResponse:
    page = summary.tracks[offset : offset + limit]
    return TrackPageResponse(total=len(summary.tracks), items=[TrackSummaryResponse.model_validate(row) for row in page])


@router.get("/proximity", response_model=ProximityPageResponse)
def get_proximity(
    offset: _Offset = 0, limit: _Limit = 50, summary: TimelineSummary = Depends(_summary)
) -> ProximityPageResponse:
    page = summary.proximity[offset : offset + limit]
    return ProximityPageResponse(
        total=len(summary.proximity), items=[ProximityStretchResponse.model_validate(row) for row in page])


@router.get("/quality-report")
def get_quality_report(
    game_id: str, session: Session = Depends(db_session)
) -> dict[str, object]:
    game = _get_game_or_404(game_id, session)
    if game.quality_report_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Quality report not yet available",
        )
    qr_path = Path(game.quality_report_path)
    if not qr_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Quality report file not found on disk",
        )
    return dict(json.loads(qr_path.read_text(encoding="utf-8")))
