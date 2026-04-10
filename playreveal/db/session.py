"""SQLAlchemy session factory and database initialisation."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from playreveal.db.models import Base

_DB_URL = "sqlite:///./playreveal.db"

engine: Engine = create_engine(
    _DB_URL,
    connect_args={"check_same_thread": False},  # required for SQLite + FastAPI
)

SessionLocal: sessionmaker[Session] = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """Create all tables if they do not yet exist. Called at app startup."""
    Base.metadata.create_all(bind=engine)
    # Migrate existing databases that predate the extraction-progress columns.
    with engine.connect() as conn:
        for stmt in (
            "ALTER TABLE game_sessions ADD COLUMN extraction_progress_pct REAL NOT NULL DEFAULT 0.0",
            "ALTER TABLE game_sessions ADD COLUMN extraction_status VARCHAR(20) NOT NULL DEFAULT 'IDLE'",
            "ALTER TABLE game_sessions ADD COLUMN extraction_cancel_requested INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE game_sessions ADD COLUMN team_a_name VARCHAR(255)",
            "ALTER TABLE game_sessions ADD COLUMN team_b_name VARCHAR(255)",
        ):
            try:
                conn.execute(__import__('sqlalchemy').text(stmt))
                conn.commit()
            except Exception:  # column already exists
                pass


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session and closes it afterwards."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
