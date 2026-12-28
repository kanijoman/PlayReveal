"""Pydantic request/response schemas for the PlayReveal API.

These are intentionally separate from domain models so that the API contract
can evolve independently of the processing pipeline.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

from playreveal.db.models import GameStatus, TeamLabel, TeamScope
from playreveal.detection.models import DetectionClass


def _as_utc(value: datetime) -> datetime:
    """The database stores UTC without a zone (SQLite CURRENT_TIMESTAMP): say so in the JSON (#121)."""
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


# Serialized with "+00:00"/"Z": a naive ISO string is read by browsers as local time.
UtcDatetime = Annotated[datetime, AfterValidator(_as_utc)]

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
    # The extraction whose clusters were shown (GET /teams): null for a game without one. Required,
    # so a stale tab cannot label the clusters of a newer extraction (#151).
    extraction_run_id: str | None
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
    created_at: UtcDatetime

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


class TeamClustersResponse(BaseModel):
    extraction_run_id: str | None
    clusters: list[TeamClusterResponse]


class GameDetailResponse(BaseModel):
    id: str
    name: str
    status: GameStatus
    analyzed_team: TeamScope
    team_a_name: str | None
    team_b_name: str | None
    created_at: UtcDatetime
    control_point_set: ControlPointSetResponse | None
    team_clusters: list[TeamClusterResponse]
    timeline_path: str | None
    quality_report_path: str | None
    video_filename: str | None = None

    model_config = {"from_attributes": True}


class HomographyPreviewResponse(BaseModel):
    bird_eye_view_base64: str
    # Worst error (m) predicting a point left out of the fit; None with fewer than five points.
    reprojection_error: float | None
    validated: bool
    # Indices (in the order sent) of the clicks that disagree with the rest (RANSAC outliers).
    outlier_indices: list[int]


class CandidateFrameResponse(BaseModel):
    second: int
    thumbnail_base64: str  # JPEG, ~320 px wide, base64-encoded


class AnalysisStatusResponse(BaseModel):
    status: GameStatus
    progress_pct: float
    current_step: str
    elapsed_s: float | None  # of the analysis going on: null when there is none
    remaining_s: float | None  # an estimate: null until there is one
    errors: list[str]


class TrackSummaryResponse(BaseModel):
    track_id: int
    detection_class: DetectionClass
    first_timestamp_ms: float
    frame_count: int
    avg_velocity_ms: float | None  # m/s; null when no speed was measured, never 0

    model_config = {"from_attributes": True}


class TrackPageResponse(BaseModel):
    total: int  # of the whole list
    items: list[TrackSummaryResponse]


class ProximityStretchResponse(BaseModel):
    track_id_a: int
    track_id_b: int
    start_ms: float
    end_ms: float
    min_distance_m: float

    model_config = {"from_attributes": True}


class ProximityPageResponse(BaseModel):
    total: int  # of the whole list
    items: list[ProximityStretchResponse]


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
    created_at: UtcDatetime
    reprojection_error: float

    model_config = {"from_attributes": True}


class SaveCalibrationProfileRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    game_id: str


# ---------------------------------------------------------------------------
# Court annotation of the calibration bench (#183)
# ---------------------------------------------------------------------------


class BenchCourtFrameResponse(BaseModel):
    frame: int  # numbered from 1, as the bench reads the clip
    points: int  # court points saved for it
    extracted: bool  # its picture is on disk (scripts/bench.py court-frames)


class BenchCourtClipResponse(BaseModel):
    clip_id: str
    width: int
    height: int
    frames: list[BenchCourtFrameResponse]


class CourtPoints(BaseModel):
    # Landmark id (playreveal/court/landmarks.py) -> (x, y) pixel of the full-resolution frame.
    points: dict[str, tuple[float, float]]


class CourtOverlayResponse(BaseModel):
    status: Literal["ok", "too_few", "degenerate"]  # too_few: under 4 points; degenerate: 3 on a line
    lines: list[list[tuple[float, float]]]  # court markings as polylines in image pixels
    residuals: dict[str, float]  # px from each point to the court drawn
    deviating: list[str]  # points off where the others put them (the court is drawn without them)
    # How far they could be checked (null when no court is drawn): exact (4 points, the court passes
    # through all of them), agree, deviating, unclear (they disagree, too few or too close to say which).
    check: Literal["exact", "agree", "deviating", "unclear"] | None
    unchecked: list[str]  # points that agree but the others place too loosely to tell (#185)
