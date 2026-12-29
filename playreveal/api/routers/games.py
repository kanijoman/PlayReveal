"""Router: the games, each with its video, and the videos that are already in the computer."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session, joinedload

from playreveal.api.dependencies import config, db_session, game_or_404, video_or_404
from playreveal.api.game_match import chosen_match, told
from playreveal.api.match_schemas import CardMatchResponse
from playreveal.api.schemas import (
    GameDetailResponse,
    GameResponse,
    LocalGameRequest,
    LocalVideoResponse,
)
from playreveal.api.transitions import Action, claim
from playreveal.api.uploaded_video import assert_readable_video, save_video
from playreveal.config import Phase1Config
from playreveal.db.models import ControlPointSet, GameSession, GameStatus
from playreveal.ingestion.local_videos import VIDEO_EXTENSIONS, local_videos

logger = logging.getLogger(__name__)

router = APIRouter(tags=["games"])

_ALLOWED_VIDEO_PREFIXES = ("video/", "application/octet-stream")


@router.post("/games", response_model=GameResponse, status_code=status.HTTP_201_CREATED)
def create_game(
    name: str = Form(..., min_length=1, max_length=255),
    video: UploadFile = ...,  # type: ignore[assignment]
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> GameResponse:
    content_type = video.content_type or ""
    original_ext = Path(video.filename or "").suffix.lower() if video.filename else ""
    content_type_ok = any(content_type.startswith(p) for p in _ALLOWED_VIDEO_PREFIXES)
    extension_ok = original_ext in VIDEO_EXTENSIONS
    if not content_type_ok and not extension_ok:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported file type (content-type: {content_type!r}, extension: {original_ext!r}). "
                   f"Supported: {', '.join(sorted(VIDEO_EXTENSIONS))}.",
        )
    file_ext = original_ext if original_ext in VIDEO_EXTENSIONS else ".mp4"
    game_id = str(uuid.uuid4())
    dest = cfg.game_dir(game_id) / f"video{file_ext}"
    save_video(video, dest, cfg.max_upload_bytes)

    return _new_game(session, GameSession(id=game_id, name=name, video_path=str(dest)))


@router.get("/videos", response_model=list[LocalVideoResponse])
def list_local_videos(cfg: Phase1Config = Depends(config)) -> list[LocalVideoResponse]:
    """Those of the folders of the settings (`video_dirs`), from the last one."""
    return [LocalVideoResponse(path=str(one.path), name=one.name, folder=one.path.parent.name, size_bytes=one.size_bytes,
                               modified=one.modified) for one in local_videos(cfg.video_dirs)]


@router.post("/games/local", response_model=GameResponse, status_code=status.HTTP_201_CREATED)
def create_local_game(
    asked: LocalGameRequest, session: Session = Depends(db_session), cfg: Phase1Config = Depends(config),
) -> GameResponse:
    """A game of a video that is used where it is: neither copied nor, when the game is deleted, deleted."""
    # Only one of the list: the API does not read any file that it is told to.
    video = next((one.path for one in local_videos(cfg.video_dirs) if str(one.path) == asked.path), None)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"There is no such video in the folders of videos: {asked.path}")
    assert_readable_video(video)
    return _new_game(session, GameSession(name=asked.name, video_path=str(video)))


def _new_game(session: Session, game: GameSession) -> GameResponse:
    session.add(game)
    session.commit()
    session.refresh(game)
    return _card(game)


def _card(game: GameSession) -> GameResponse:
    going = game.status == GameStatus.ANALYZING
    return GameResponse(
        id=game.id, name=game.name, status=game.status, team_a_name=game.team_a_name, team_b_name=game.team_b_name,
        created_at=game.created_at, progress_pct=game.analysis_progress_pct if going else None,
        remaining_s=game.analysis_remaining_s if going else None,
        match=CardMatchResponse.of(chosen_match(game.official_match)) if game.official_match else None)


@router.get("/games", response_model=list[GameResponse])
def list_games(session: Session = Depends(db_session)) -> list[GameResponse]:
    games = session.query(GameSession).options(joinedload(GameSession.official_match)).order_by(GameSession.created_at.desc())
    return [_card(game) for game in games]


@router.get("/games/{game_id}", response_model=GameDetailResponse)
def get_game(game_id: str, session: Session = Depends(db_session)) -> GameDetailResponse:
    game = game_or_404(game_id, session)
    cps: ControlPointSet | None = game.control_point_set
    return GameDetailResponse(
        id=game.id,
        name=game.name,
        status=game.status,
        team_a_name=game.team_a_name,
        team_b_name=game.team_b_name,
        created_at=game.created_at,
        control_point_set=(
            None
            if cps is None
            else {"validated": cps.validated, "reprojection_error": cps.reprojection_error}
        ),
        timeline_path=game.timeline_path,
        quality_report_path=game.quality_report_path,
        video_filename=Path(game.video_path).name if game.video_path else None,
        video_found=Path(game.video_path).is_file(),
        match=told(game.official_match) if game.official_match else None,
    )


@router.get("/games/{game_id}/video")
def watch_video(video: Path = Depends(video_or_404)) -> FileResponse:
    """By parts (`Range`), as a player asks for it."""
    return FileResponse(video, filename=video.name, content_disposition_type="inline")


@router.delete("/games/{game_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_game(
    game_id: str,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),
) -> None:
    """Delete the game, its folder and its results. A video that is outside that folder stays.

    The guarded no-op ``claim`` takes SQLite's write lock, so no analysis can start
    until this transaction ends. The folder is moved aside before the row goes: if it is in use the
    game stays whole with a readable error, and a failure removing the moved folder cannot undo the
    delete (it only leaves a ``.deleting-*`` folder, logged).
    """
    claim(session, game_id, Action.DELETE)
    game = game_or_404(game_id, session)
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
