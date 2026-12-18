"""Router: analysis pipeline control."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.schemas import AnalysisStatusResponse
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus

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

    # Throttle DB writes: only commit when pct changes by ≥ 5 points
    _last_committed_pct: list[float] = [-1.0]

    def _progress_cb(pct: float, step: str) -> None:
        if pct - _last_committed_pct[0] < 5.0 and pct < 100.0:
            return
        _last_committed_pct[0] = pct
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

        game.status = GameStatus.ANALYZING
        game.analysis_progress_pct = 0.0
        game.analysis_current_step = "Starting pipeline"
        session.commit()

        pipeline = Phase1Pipeline(cfg)
        result = pipeline.run(
            Path(game.video_path),
            homography_matrix=homography_matrix,
            progress_cb=_progress_cb,
        )

        if result.success and result.timeline_path is not None:
            game.status = GameStatus.DONE
            game.timeline_path = str(result.timeline_path)
            if result.quality_report is not None:
                qr_path = cfg.game_dir(game_id) / "quality_report.json"
                qr_path.write_text(result.quality_report.model_dump_json(indent=2), encoding="utf-8")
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
    game = _get_game_or_404(game_id, session)
    if game.status != GameStatus.READY:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Game must be in READY status to start analysis (current: {game.status})",
        )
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


@router.get("/report")
def get_report(game_id: str, session: Session = Depends(db_session)) -> dict[str, object]:
    game = _get_game_or_404(game_id, session)
    if game.timeline_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report not yet available",
        )
    timeline_path = Path(game.timeline_path)
    if not timeline_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Report file not found on disk",
        )
    return dict(json.loads(timeline_path.read_text(encoding="utf-8")))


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
