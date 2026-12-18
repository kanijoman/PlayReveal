"""Router: team identification (POST /extract, GET /, POST /assign)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.extraction_task import run_extraction_background
from playreveal.api.schemas import AssignTeamsRequest, ExtractionStatusResponse, TeamClusterResponse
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
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> dict[str, str]:
    """Kick off detection-based color extraction in background; returns 202."""
    game = _get_game_or_404(game_id, session)

    # Reset extraction state so polling starts fresh
    game.extraction_status = "RUNNING"
    game.extraction_progress_pct = 0.0
    session.commit()

    background_tasks.add_task(run_extraction_background, game_id, game.video_path, cfg)
    return {"message": "Extraction started"}


@router.post("/extract-cancel", status_code=status.HTTP_200_OK)
def cancel_extraction(
    game_id: str,
    session: Session = Depends(db_session),
) -> dict[str, str]:
    """Set extraction_cancel_requested so the background task stops at its next check."""
    game = _get_game_or_404(game_id, session)
    game.extraction_cancel_requested = True
    session.commit()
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
    )


@router.get("", response_model=list[TeamClusterResponse])
def get_team_clusters(
    game_id: str, session: Session = Depends(db_session)
) -> list[TeamClusterResponse]:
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
    return result


@router.post("/assign", status_code=status.HTTP_200_OK)
def assign_teams(
    game_id: str,
    body: AssignTeamsRequest,
    session: Session = Depends(db_session),
) -> dict[str, str]:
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

    all_assigned = all(c.assigned_label is not None for c in game.clusters)
    if all_assigned:
        game.status = GameStatus.READY
    session.commit()
    return {"message": "Team assignments saved"}
