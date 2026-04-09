"""Router: game session management (POST /games, GET /games, GET /games/{id})."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.schemas import (
    GameDetailResponse,
    GameResponse,
    TeamClusterResponse,
)
from playreveal.config import Phase1Config
from playreveal.db.models import ControlPointSet, GameSession, TeamCluster, TeamScope

router = APIRouter(prefix="/games", tags=["games"])

_ALLOWED_VIDEO_PREFIXES = ("video/", "application/octet-stream")
_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m2ts", ".mts", ".webm", ".flv"}


def _assert_game_exists(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _save_video(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with dest.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Video exceeds maximum allowed size",
                )
            out.write(chunk)


def _parse_hsv(raw: str | None) -> list[float]:
    """Parse stored dominant_color_hsv JSON string into a [H, S, V] float list."""
    if not raw:
        return [0.0, 0.0, 0.0]
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [float(v) for v in parsed[:3]]
        if isinstance(parsed, dict):
            return [float(parsed.get("h", 0)), float(parsed.get("s", 0)), float(parsed.get("v", 0))]
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return [0.0, 0.0, 0.0]


def _build_cluster_response(cluster: TeamCluster, game_id: str) -> TeamClusterResponse:
    try:
        thumbnails: list[str] = json.loads(cluster.thumbnail_paths)
    except (json.JSONDecodeError, TypeError):
        thumbnails = []
    urls = [f"/media/{game_id}/thumbnails/{Path(p).name}" for p in thumbnails]
    return TeamClusterResponse(
        cluster_index=cluster.cluster_index,
        dominant_color_hsv=_parse_hsv(cluster.dominant_color_hsv),
        assigned_label=cluster.assigned_label,
        thumbnail_urls=urls,
    )


@router.post("", response_model=GameResponse, status_code=status.HTTP_201_CREATED)
async def create_game(
    name: str = Form(..., min_length=1, max_length=255),
    analyzed_team: TeamScope = Form(...),
    video: UploadFile = ...,  # type: ignore[assignment]
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> GameSession:
    content_type = video.content_type or ""
    original_ext = Path(video.filename or "").suffix.lower() if video.filename else ""
    content_type_ok = any(content_type.startswith(p) for p in _ALLOWED_VIDEO_PREFIXES)
    extension_ok = original_ext in _ALLOWED_VIDEO_EXTENSIONS
    if not content_type_ok and not extension_ok:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file type (content-type: {content_type!r}, extension: {original_ext!r}). "
                   f"Supported: {', '.join(sorted(_ALLOWED_VIDEO_EXTENSIONS))}.",
        )
    file_ext = original_ext if original_ext in _ALLOWED_VIDEO_EXTENSIONS else ".mp4"
    game_id = str(uuid.uuid4())
    dest = cfg.game_dir(game_id) / f"video{file_ext}"
    _save_video(video, dest, cfg.max_upload_bytes)

    game = GameSession(
        id=game_id,
        name=name,
        video_path=str(dest),
        analyzed_team=analyzed_team,
    )
    session.add(game)
    session.commit()
    session.refresh(game)
    return game


@router.get("", response_model=list[GameResponse])
def list_games(session: Session = Depends(db_session)) -> list[GameSession]:
    return session.query(GameSession).order_by(GameSession.created_at.desc()).all()


@router.get("/{game_id}", response_model=GameDetailResponse)
def get_game(game_id: str, session: Session = Depends(db_session)) -> GameDetailResponse:
    game = _assert_game_exists(game_id, session)
    cps: ControlPointSet | None = game.control_point_set
    clusters = [_build_cluster_response(c, game_id) for c in game.clusters]
    return GameDetailResponse(
        id=game.id,
        name=game.name,
        status=game.status,
        analyzed_team=game.analyzed_team,
        created_at=game.created_at,
        control_point_set=(
            None
            if cps is None
            else {"validated": cps.validated, "reprojection_error": cps.reprojection_error}
        ),
        team_clusters=clusters,
        timeline_path=game.timeline_path,
        quality_report_path=game.quality_report_path,
    )


@router.delete("/{game_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_game(
    game_id: str,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> None:
    game = _assert_game_exists(game_id, session)
    game_dir = cfg.game_dir(game_id)
    session.delete(game)
    session.commit()
    if game_dir.exists():
        shutil.rmtree(game_dir)
