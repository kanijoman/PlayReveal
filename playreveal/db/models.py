"""SQLAlchemy ORM models for PlayReveal.

These models represent persistence only — no business logic here.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class GameStatus(enum.StrEnum):
    UPLOADED = "UPLOADED"
    TEAM_ASSIGNMENT = "TEAM_ASSIGNMENT"
    READY = "READY"
    ANALYZING = "ANALYZING"
    DONE = "DONE"
    FAILED = "FAILED"


class TeamScope(enum.StrEnum):
    TEAM_A = "TEAM_A"
    TEAM_B = "TEAM_B"
    BOTH = "BOTH"


class TeamLabel(enum.StrEnum):
    TEAM_A = "TEAM_A"
    TEAM_B = "TEAM_B"
    REFEREE = "REFEREE"
    OTHER = "OTHER"


class GameSession(Base):
    __tablename__ = "game_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    video_path: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    status: Mapped[GameStatus] = mapped_column(
        Enum(GameStatus), default=GameStatus.UPLOADED, nullable=False
    )
    analyzed_team: Mapped[TeamScope] = mapped_column(Enum(TeamScope), nullable=False)
    team_a_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    team_b_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    analysis_progress_pct: Mapped[float] = mapped_column(default=0.0, nullable=False)
    analysis_current_step: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    analysis_started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    analysis_remaining_s: Mapped[float | None] = mapped_column(nullable=True)
    analysis_errors: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    extraction_progress_pct: Mapped[float] = mapped_column(default=0.0, nullable=False)
    extraction_status: Mapped[str] = mapped_column(String(20), default="IDLE", nullable=False)
    extraction_cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # The run that owns the extraction fields: a task that is no longer the current one stops and
    # publishes nothing (cancel and relaunch must not leave two runs writing).
    extraction_run_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    extraction_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    timeline_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    quality_report_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    clusters: Mapped[list[TeamCluster]] = relationship(
        "TeamCluster", back_populates="game", cascade="all, delete-orphan"
    )
    control_point_set: Mapped[ControlPointSet | None] = relationship(
        "ControlPointSet", back_populates="game", uselist=False, cascade="all, delete-orphan"
    )


class TeamCluster(Base):
    __tablename__ = "team_clusters"
    __table_args__ = (UniqueConstraint("game_id", "cluster_index", name="uq_team_clusters_game_index"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(String(36), ForeignKey("game_sessions.id"), nullable=False)
    cluster_index: Mapped[int] = mapped_column(Integer, nullable=False)
    dominant_color_hsv: Mapped[str] = mapped_column(Text, nullable=False)  # JSON
    assigned_label: Mapped[TeamLabel | None] = mapped_column(Enum(TeamLabel), nullable=True)
    thumbnail_paths: Mapped[str] = mapped_column(Text, default="[]")  # JSON array

    game: Mapped[GameSession] = relationship("GameSession", back_populates="clusters")


class ControlPointSet(Base):
    __tablename__ = "control_point_sets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("game_sessions.id"), nullable=False, unique=True
    )
    points_json: Mapped[str] = mapped_column(Text, nullable=False)
    homography_matrix_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    reprojection_error: Mapped[float | None] = mapped_column(nullable=True)
    validated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # Resolution the clicks were made on: the homography is in these pixels (#123).
    frame_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    game: Mapped[GameSession] = relationship("GameSession", back_populates="control_point_set")


class CalibrationProfile(Base):
    """Named, reusable calibration saved from a validated game calibration."""

    __tablename__ = "calibration_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    points_json: Mapped[str] = mapped_column(Text, nullable=False)
    homography_matrix_json: Mapped[str] = mapped_column(Text, nullable=False)
    reprojection_error: Mapped[float] = mapped_column(nullable=False)
    # Resolution of the calibrated video; None for profiles saved before it was recorded.
    frame_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
