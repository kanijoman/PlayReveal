"""Pydantic request/response schemas for the PlayReveal API.

These are intentionally separate from domain models so that the API contract
can evolve independently of the processing pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from playreveal.db.models import GameStatus, TeamLabel, TeamScope

# ---------------------------------------------------------------------------
# Shared sub-schemas
# ---------------------------------------------------------------------------


class ControlPointIn(BaseModel):
    pixel_x: int = Field(..., ge=0)
    pixel_y: int = Field(..., ge=0)
    court_x_m: float
    court_y_m: float


class TeamAssignmentIn(BaseModel):
    cluster_index: int = Field(..., ge=0)
    label: TeamLabel


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class CreateGameRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    analyzed_team: TeamScope
    team_a_name: str | None = Field(None, max_length=255)
    team_b_name: str | None = Field(None, max_length=255)


class SubmitControlPointsRequest(BaseModel):
    points: list[ControlPointIn] = Field(..., min_length=4)


class AssignTeamsRequest(BaseModel):
    assignments: list[TeamAssignmentIn] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Response bodies
# ---------------------------------------------------------------------------


class GameResponse(BaseModel):
    id: str
    name: str
    status: GameStatus
    analyzed_team: TeamScope
    team_a_name: str | None
    team_b_name: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ControlPointSetResponse(BaseModel):
    validated: bool
    reprojection_error: float | None

    model_config = {"from_attributes": True}


class TeamClusterResponse(BaseModel):
    cluster_index: int
    dominant_color_hsv: list[float]  # [H, S, V] OpenCV format (H: 0-179, S/V: 0-255)
    assigned_label: TeamLabel | None
    suggested_label: TeamLabel | None = None
    suggestion_confidence: float | None = None
    thumbnail_urls: list[str]

    model_config = {"from_attributes": True}


class GameDetailResponse(BaseModel):
    id: str
    name: str
    status: GameStatus
    analyzed_team: TeamScope
    team_a_name: str | None
    team_b_name: str | None
    created_at: datetime
    control_point_set: ControlPointSetResponse | None
    team_clusters: list[TeamClusterResponse]
    timeline_path: str | None
    quality_report_path: str | None
    video_filename: str | None = None

    model_config = {"from_attributes": True}


class HomographyPreviewResponse(BaseModel):
    bird_eye_view_base64: str
    reprojection_error: float


class CandidateFrameResponse(BaseModel):
    second: int
    thumbnail_base64: str  # JPEG, ~320 px wide, base64-encoded


class AnalysisStatusResponse(BaseModel):
    status: GameStatus
    progress_pct: float
    current_step: str
    errors: list[str]


class ExtractionStatusResponse(BaseModel):
    extraction_status: Literal["IDLE", "RUNNING", "DONE", "ERROR", "CANCELLED"]
    extraction_progress_pct: float
    extraction_error: str | None = None  # why the last run ended in ERROR


# ---------------------------------------------------------------------------
# Calibration profiles
# ---------------------------------------------------------------------------


class CalibrationProfileResponse(BaseModel):
    id: int
    name: str
    created_at: datetime
    reprojection_error: float

    model_config = {"from_attributes": True}


class SaveCalibrationProfileRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    game_id: str
