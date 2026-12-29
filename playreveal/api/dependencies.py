"""FastAPI dependencies: the database session, the settings, and the game and the analysis that a request is about."""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path

from fastapi import Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.config import Phase1Config, get_config
from playreveal.db.models import GameSession
from playreveal.db.session import get_session
from playreveal.export.models import TimelineSummary
from playreveal.identification.models import TeamKit
from playreveal.metrics.summary import summary_of

logger = logging.getLogger(__name__)


def db_session() -> Generator[Session, None, None]:
    """Yields a SQLAlchemy session. Use via FastAPI Depends."""
    yield from get_session()


def config(session: Session = Depends(db_session)) -> Phase1Config:  # noqa: B008
    """Returns the global Phase1Config. Injected into route handlers."""
    return get_config()


def game_or_404(game_id: str, session: Session = Depends(db_session)) -> GameSession:  # noqa: B008
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def video_or_404(game: GameSession = Depends(game_or_404)) -> Path:  # noqa: B008
    """The video of a game, which may be outside its folder: whoever has it there can move it."""
    video = Path(game.video_path)
    if not video.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"The video is no longer where it was: {video}")
    return video


def summary_or_error(game: GameSession = Depends(game_or_404)) -> TimelineSummary:  # noqa: B008
    """What the report lists of the analysis of a game."""
    if game.timeline_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report not yet available")
    try:
        return summary_of(Path(game.timeline_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Report file not found on disk") from exc
    except ValueError as exc:  # cut short, or written by a version whose timeline was another
        logger.exception("The analysis of game %s cannot be read", game.id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The analysis cannot be read: its files are incomplete or from another version",
        ) from exc


def kits_seen(game: GameSession) -> list[TeamKit]:
    """What each team wears; none if the game is not analysed, or its analysis cannot be read."""
    try:
        return list(summary_or_error(game).teams)
    except HTTPException:
        return []
