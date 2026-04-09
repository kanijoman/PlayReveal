"""FastAPI dependencies: DB session and config injection."""

from __future__ import annotations

from collections.abc import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from playreveal.config import Phase1Config, get_config
from playreveal.db.session import get_session


def db_session() -> Generator[Session, None, None]:
    """Yields a SQLAlchemy session. Use via FastAPI Depends."""
    yield from get_session()


def config(session: Session = Depends(db_session)) -> Phase1Config:  # noqa: B008
    """Returns the global Phase1Config. Injected into route handlers."""
    return get_config()
