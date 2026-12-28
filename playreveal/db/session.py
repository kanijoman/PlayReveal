"""SQLAlchemy session factory and database initialisation."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine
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
    # Migrate existing databases that predate some of the columns.
    with engine.connect() as conn:
        for stmt in (
            "ALTER TABLE game_sessions ADD COLUMN extraction_progress_pct REAL NOT NULL DEFAULT 0.0",
            "ALTER TABLE game_sessions ADD COLUMN extraction_status VARCHAR(20) NOT NULL DEFAULT 'IDLE'",
            "ALTER TABLE game_sessions ADD COLUMN extraction_cancel_requested INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE game_sessions ADD COLUMN team_a_name VARCHAR(255)",
            "ALTER TABLE game_sessions ADD COLUMN team_b_name VARCHAR(255)",
            "ALTER TABLE game_sessions ADD COLUMN extraction_run_id VARCHAR(36)",
            "ALTER TABLE game_sessions ADD COLUMN extraction_error TEXT",
            "ALTER TABLE control_point_sets ADD COLUMN frame_width INTEGER",
            "ALTER TABLE control_point_sets ADD COLUMN frame_height INTEGER",
            "ALTER TABLE calibration_profiles ADD COLUMN frame_width INTEGER",
            "ALTER TABLE calibration_profiles ADD COLUMN frame_height INTEGER",
            "ALTER TABLE game_sessions ADD COLUMN analysis_started_at DATETIME",
            "ALTER TABLE game_sessions ADD COLUMN analysis_remaining_s FLOAT",
        ):
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception:  # column already exists
                pass
        _enforce_unique_clusters(conn)


def _enforce_unique_clusters(conn: Connection) -> None:
    """Databases made before the unique constraint may hold duplicate (game, cluster_index) rows
    (a double click on "Extract"): keep the oldest of each, then add the index."""
    conn.execute(text(
        "DELETE FROM team_clusters WHERE id NOT IN "
        "(SELECT MIN(id) FROM team_clusters GROUP BY game_id, cluster_index)"
    ))
    conn.execute(text(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_team_clusters_game_index "
        "ON team_clusters (game_id, cluster_index)"
    ))
    conn.commit()


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency: yields a DB session and closes it afterwards."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
