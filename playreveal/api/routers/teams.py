"""Router: team identification (POST /extract, GET /, POST /assign)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy import update
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.extraction_task import run_extraction_background
from playreveal.api.schemas import (
    AssignTeamsRequest,
    ExtractionStatusResponse,
    TeamClusterResponse,
    TeamClustersResponse,
)
from playreveal.api.transitions import EXTRACTION_RUNNING, Action, claim, start_extraction
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus
from playreveal.utils.serialization import parse_hsv as _parse_hsv

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/games/{game_id}/teams", tags=["teams"])


def _get_game_or_404(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


@router.post("/extract", status_code=status.HTTP_202_ACCEPTED)
def extract_team_colors(
    game_id: str,
    background_tasks: BackgroundTasks,
    discard_analysis: bool = False,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> dict[str, str]:
    """Kick off detection-based color extraction in background; returns 202.

    409 unless the game is idle, or a previous run was cancelled and has not stopped yet (it is
    replaced). Redoing the teams of a finished analysis invalidates it: only with *discard_analysis*.
    """
    game = _get_game_or_404(game_id, session)
    run_id = start_extraction(session, game_id, discard_analysis=discard_analysis)
    background_tasks.add_task(run_extraction_background, game_id, game.video_path, cfg, run_id)
    return {"message": "Extraction started"}


@router.post("/extract-cancel", status_code=status.HTTP_200_OK)
def cancel_extraction(
    game_id: str,
    session: Session = Depends(db_session),
) -> dict[str, str]:
    """Ask the running extraction to stop at its next check (409 if none is running)."""
    _get_game_or_404(game_id, session)
    done = session.execute(
        update(GameSession)
        .where(GameSession.id == game_id, GameSession.extraction_status == EXTRACTION_RUNNING)
        .values(extraction_cancel_requested=True)
    )
    session.commit()
    if done.rowcount != 1:  # type: ignore[attr-defined]
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="No colour extraction is running")
    return {"message": "Cancellation requested"}


@router.get("/extract-status", response_model=ExtractionStatusResponse)
def get_extraction_status(
    game_id: str,
    session: Session = Depends(db_session),
) -> ExtractionStatusResponse:
    """Return current extraction progress for polling."""
    game = _get_game_or_404(game_id, session)
    return ExtractionStatusResponse(
        extraction_status=game.extraction_status,
        extraction_progress_pct=game.extraction_progress_pct,
        extraction_error=game.extraction_error,
    )


@router.get("", response_model=TeamClustersResponse)
def get_team_clusters(
    game_id: str, session: Session = Depends(db_session)
) -> TeamClustersResponse:
    """The clusters and the extraction run that generated them (to send back when assigning).

    While a run is going the game already holds its id but still the clusters of the previous
    one: no run is vouched for then, so labels read now are refused once the new run publishes.
    """
    game = _get_game_or_404(game_id, session)
    result = []
    for cluster in sorted(game.clusters, key=lambda c: c.cluster_index):
        try:
            thumbnails: list[str] = json.loads(cluster.thumbnail_paths)
        except (json.JSONDecodeError, TypeError):
            thumbnails = []
        urls = [f"/media/{game_id}/thumbnails/{Path(p).name}" for p in thumbnails]

        hsv = _parse_hsv(cluster.dominant_color_hsv)
        from playreveal.identification.models import JerseyColor  # noqa: PLC0415
        from playreveal.identification.team_clusterer import suggest_label_safe  # noqa: PLC0415

        suggestion = suggest_label_safe(JerseyColor(h_mean=hsv[0], s_mean=hsv[1], v_mean=hsv[2], h_std=0.0))
        suggested_label, suggestion_confidence = suggestion if suggestion else (None, None)

        result.append(
            TeamClusterResponse(
                cluster_index=cluster.cluster_index,
                dominant_color_hsv=hsv,
                assigned_label=cluster.assigned_label,
                suggested_label=suggested_label,
                suggestion_confidence=suggestion_confidence,
                thumbnail_urls=urls,
            )
        )
    running = game.extraction_status == EXTRACTION_RUNNING
    return TeamClustersResponse(
        extraction_run_id=None if running else game.extraction_run_id, clusters=result)


@router.post("/assign", status_code=status.HTTP_200_OK)
def assign_teams(
    game_id: str,
    body: AssignTeamsRequest,
    session: Session = Depends(db_session),
) -> dict[str, str]:
    # The guarded no-op claim takes the write lock first: the clusters are read, labelled and the
    # destination status computed under it, so a concurrent assignment cannot slip in between.
    # Bound to the run whose clusters the user saw: a newer extraction recreates the same indices.
    claim(session, game_id, Action.ASSIGN_TEAMS, extraction_run_id=body.extraction_run_id)
    game = _get_game_or_404(game_id, session)
    cluster_map = {c.cluster_index: c for c in game.clusters}
    for assignment in body.assignments:
        cluster = cluster_map.get(assignment.cluster_index)
        if cluster is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Cluster {assignment.cluster_index} not found",
            )
        cluster.assigned_label = assignment.label

    # all([]) is True: a game without clusters is never ready.
    all_assigned = bool(game.clusters) and all(c.assigned_label is not None for c in game.clusters)
    game.status = GameStatus.READY if all_assigned else GameStatus.TEAM_ASSIGNMENT
    session.commit()
    return {"message": "Team assignments saved"}
