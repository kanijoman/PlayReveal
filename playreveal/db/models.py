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
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class GameStatus(enum.StrEnum):
    UPLOADED = "UPLOADED"
    ANALYZING = "ANALYZING"
    DONE = "DONE"
    FAILED = "FAILED"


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
    # Which club each team of its analysis is (`identification.models.Team`), when somebody says it.
    team_a_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    team_b_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    analysis_progress_pct: Mapped[float] = mapped_column(default=0.0, nullable=False)
    analysis_current_step: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    analysis_started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    analysis_remaining_s: Mapped[float | None] = mapped_column(nullable=True)
    analysis_errors: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    timeline_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    quality_report_path: Mapped[str | None] = mapped_column(Text, nullable=True)

    control_point_set: Mapped[ControlPointSet | None] = relationship(
        "ControlPointSet", back_populates="game", uselist=False, cascade="all, delete-orphan"
    )
    official_match: Mapped[OfficialMatch | None] = relationship("OfficialMatch", uselist=False, cascade="all, delete-orphan")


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


class OfficialMatch(Base):
    """The official match that the video of a game is of, when somebody has chosen it (#220)."""

    __tablename__ = "official_matches"

    game_id: Mapped[str] = mapped_column(String(36), ForeignKey("game_sessions.id"), primary_key=True)
    chosen_json: Mapped[str] = mapped_column(Text, nullable=False)  # matches.models.ChosenMatch
    # Which team of the analysis (`identification.models.Team`) is the home club; null while it is not known.
    home_team: Mapped[str | None] = mapped_column(String(1), nullable=True)
    # Somebody has said it: another analysis does not change it.
    home_team_said: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)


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
