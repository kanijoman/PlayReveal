"""Router: analysis pipeline control."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from playreveal.api.analysis_task import run_analysis
from playreveal.api.dependencies import (
    config,
    db_session,
    game_or_404,
    summary_or_error,
    video_or_404,
)
from playreveal.api.schemas import (
    AnalysisStatusResponse,
    ProximityPageResponse,
    ProximityStretchResponse,
    TrackPageResponse,
    TrackSummaryResponse,
)
from playreveal.api.transitions import NO_ANALYSIS, Action, claim
from playreveal.config import Phase1Config
from playreveal.db.models import GameStatus
from playreveal.export.models import TimelineSummary
from playreveal.pipeline.steps import AnalysisStep

router = APIRouter(prefix="/games/{game_id}/analysis", tags=["analysis"])


@router.post("/start", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(video_or_404)])
def start_analysis(
    game_id: str,
    background_tasks: BackgroundTasks,
    discard_analysis: bool = False,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> dict[str, str]:
    """Analyse a game. One already analysed, only with *discard_analysis*: it loses its report."""
    # The claim is the check: it moves the game to ANALYZING in this request, so a second start
    # (another tab) is a 409 instead of a second pipeline.
    claim(
        session, game_id, Action.START_ANALYSIS, GameStatus.ANALYZING, discard_analysis=discard_analysis,
        **NO_ANALYSIS | {"analysis_current_step": AnalysisStep.STARTING.value, "analysis_started_at": func.now()},
    )
    session.commit()
    background_tasks.add_task(run_analysis, game_id, cfg)
    return {"message": "Analysis started"}


@router.get("/status", response_model=AnalysisStatusResponse)
def get_analysis_status(
    game_id: str, session: Session = Depends(db_session)
) -> AnalysisStatusResponse:
    game = game_or_404(game_id, session)
    try:
        errors: list[str] = json.loads(game.analysis_errors or "[]")
    except (json.JSONDecodeError, TypeError):
        errors = []
    going, began = game.status == GameStatus.ANALYZING, game.analysis_started_at
    return AnalysisStatusResponse(
        status=game.status,
        progress_pct=game.analysis_progress_pct,
        current_step=game.analysis_current_step,
        elapsed_s=(datetime.now(UTC) - began.replace(tzinfo=UTC)).total_seconds() if going and began else None,
        remaining_s=game.analysis_remaining_s if going else None,
        errors=errors,
    )


# A page of a list: those of a match have tens of thousands of rows.
_Offset = Annotated[int, Query(ge=0)]
_Limit = Annotated[int, Query(ge=1, le=200)]


@router.get("/tracks", response_model=TrackPageResponse)
def get_tracks(offset: _Offset = 0, limit: _Limit = 50, summary: TimelineSummary = Depends(summary_or_error)) -> TrackPageResponse:
    page = summary.tracks[offset : offset + limit]
    return TrackPageResponse(total=len(summary.tracks), items=[TrackSummaryResponse.model_validate(row) for row in page])


@router.get("/proximity", response_model=ProximityPageResponse)
def get_proximity(
    offset: _Offset = 0, limit: _Limit = 50, summary: TimelineSummary = Depends(summary_or_error)
) -> ProximityPageResponse:
    page = summary.proximity[offset : offset + limit]
    return ProximityPageResponse(
        total=len(summary.proximity), items=[ProximityStretchResponse.model_validate(row) for row in page])


@router.get("/quality-report")
def get_quality_report(
    game_id: str, session: Session = Depends(db_session)
) -> dict[str, object]:
    game = game_or_404(game_id, session)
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
