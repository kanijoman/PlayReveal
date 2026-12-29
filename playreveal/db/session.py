"""SQLAlchemy session factory and database initialisation."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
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
    # Migrate existing databases of other versions.
    with engine.connect() as conn:
        for stmt in (
            "ALTER TABLE game_sessions ADD COLUMN team_a_name VARCHAR(255)",
            "ALTER TABLE game_sessions ADD COLUMN team_b_name VARCHAR(255)",
            "ALTER TABLE control_point_sets ADD COLUMN frame_width INTEGER",
            "ALTER TABLE control_point_sets ADD COLUMN frame_height INTEGER",
            "ALTER TABLE calibration_profiles ADD COLUMN frame_width INTEGER",
            "ALTER TABLE calibration_profiles ADD COLUMN frame_height INTEGER",
            "ALTER TABLE game_sessions ADD COLUMN analysis_started_at DATETIME",
            "ALTER TABLE game_sessions ADD COLUMN analysis_remaining_s FLOAT",
            # From when the teams were told apart by hand before the analysis (#219): what is left of that step.
            *(f"ALTER TABLE game_sessions DROP COLUMN {column}" for column in (
                "analyzed_team", "extraction_progress_pct", "extraction_status", "extraction_cancel_requested",
                "extraction_run_id", "extraction_error")),
            "UPDATE game_sessions SET status = 'UPLOADED' WHERE status IN ('TEAM_ASSIGNMENT', 'READY')",
        ):
            try:
                conn.execute(text(stmt))
                conn.commit()
            except OperationalError:  # it already is, or already is not, there
                pass


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session and closes it afterwards."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
