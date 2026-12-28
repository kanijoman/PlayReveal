"""Router: game session management (POST /games, GET /games, GET /games/{id})."""

from __future__ import annotations

import json
import logging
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
from playreveal.api.transitions import Action, claim
from playreveal.config import Phase1Config
from playreveal.db.models import ControlPointSet, GameSession, TeamCluster, TeamScope
from playreveal.utils.serialization import parse_hsv as _parse_hsv

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/games", tags=["games"])

_ALLOWED_VIDEO_PREFIXES = ("video/", "application/octet-stream")
_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".ts", ".m2ts", ".mts", ".webm", ".flv"}


def _assert_game_exists(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _copy_limited(upload: UploadFile, dest: Path, max_bytes: int) -> bool:
    """Copy the upload to *dest*; False if it exceeds *max_bytes* (the file is closed either way)."""
    written = 0
    with dest.open("wb") as out:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                return False
            out.write(chunk)
    return True


def _assert_readable_video(path: Path) -> None:
    """422 unless OpenCV opens *path*, reads its first frame and reports a frame rate."""
    import cv2  # lazy: heavy import

    cap = cv2.VideoCapture(str(path))
    try:
        readable = cap.isOpened() and cap.read()[0] and (cap.get(cv2.CAP_PROP_FPS) or 0.0) > 0
    finally:
        cap.release()  # before the caller deletes the folder (Windows keeps open files locked)
    if not readable:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The file is not a readable video (it could not be decoded)",
        )


def _save_video(upload: UploadFile, dest: Path, max_bytes: int) -> None:
    """Store the upload as the game's video; any failure leaves no game folder behind."""
    game_dir = dest.parent
    game_dir.mkdir(parents=True, exist_ok=True)
    try:
        if not _copy_limited(upload, dest, max_bytes):
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"The video is larger than the maximum allowed ({max_bytes / 1024**3:.0f} GB)",
            )
        _assert_readable_video(dest)
    except BaseException as why:
        shutil.rmtree(game_dir, ignore_errors=True)
        if isinstance(why, OSError):  # the disk is full
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE, detail=f"The video cannot be stored: {why.strerror}",
            ) from why
        raise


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
def create_game(
    name: str = Form(..., min_length=1, max_length=255),
    analyzed_team: TeamScope = Form(...),
    team_a_name: str | None = Form(None, max_length=255),
    team_b_name: str | None = Form(None, max_length=255),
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
        team_a_name=team_a_name or None,
        team_b_name=team_b_name or None,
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
        team_a_name=game.team_a_name,
        team_b_name=game.team_b_name,
        created_at=game.created_at,
        control_point_set=(
            None
            if cps is None
            else {"validated": cps.validated, "reprojection_error": cps.reprojection_error}
        ),
        team_clusters=clusters,
        timeline_path=game.timeline_path,
        quality_report_path=game.quality_report_path,
        video_filename=Path(game.video_path).name if game.video_path else None,
    )


@router.delete("/{game_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_game(
    game_id: str,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> None:
    """Delete the game, its files and its results.

    The guarded no-op ``claim`` takes SQLite's write lock, so no analysis or extraction can start
    until this transaction ends. The folder is moved aside before the row goes: if it is in use the
    game stays whole with a readable error, and a failure removing the moved folder cannot undo the
    delete (it only leaves a ``.deleting-*`` folder, logged).
    """
    claim(session, game_id, Action.DELETE)
    game = _assert_game_exists(game_id, session)
    game_dir = cfg.game_dir(game_id)
    moved = _move_aside(game_dir) if game_dir.exists() else None
    try:
        session.delete(game)
        session.commit()
    except Exception:
        if moved is not None:
            moved.rename(game_dir)
        raise
    if moved is not None:
        try:
            shutil.rmtree(moved)
        except OSError:
            logger.warning("Could not remove %s after deleting game %s", moved, game_id, exc_info=True)


def _move_aside(game_dir: Path) -> Path:
    """Rename the game folder out of the way (atomic, same parent); 409 if its files are in use."""
    target = game_dir.with_name(f".deleting-{game_dir.name}-{uuid.uuid4().hex[:8]}")
    try:
        game_dir.rename(target)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"The game's files are in use and could not be deleted; try again later ({exc})",
        ) from exc
    return target
