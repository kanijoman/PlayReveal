"""Pydantic request/response schemas for the PlayReveal API.

These are intentionally separate from domain models so that the API contract
can evolve independently of the processing pipeline.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, field_validator

from playreveal.api.match_schemas import CardMatchResponse, GameMatchResponse
from playreveal.db.models import GameStatus
from playreveal.detection.models import DetectionClass
from playreveal.identification.models import Team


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


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class LocalGameRequest(BaseModel):
    """A game of a video of `GET /videos`."""

    name: str = Field(..., min_length=1, max_length=255)
    path: str


class SubmitControlPointsRequest(BaseModel):
    points: list[ControlPointIn] = Field(..., min_length=4)


class TeamNamesRequest(BaseModel):
    """Which club each team is; null or empty, not said."""

    a: str | None = Field(None, max_length=255)
    b: str | None = Field(None, max_length=255)

    @field_validator("a", "b")
    @classmethod
    def _nothing_is_no_name(cls, name: str | None) -> str | None:
        return (name or "").strip() or None


# ---------------------------------------------------------------------------
# Response bodies
# ---------------------------------------------------------------------------


class GameResponse(BaseModel):
    id: str
    name: str
    status: GameStatus
    team_a_name: str | None
    team_b_name: str | None
    created_at: UtcDatetime
    progress_pct: float | None  # of the analysis going on: null when there is none
    remaining_s: float | None
    match: CardMatchResponse | None


class LocalVideoResponse(BaseModel):
    """One that is already in the computer of the server."""

    path: str
    name: str
    folder: str
    size_bytes: int
    modified: UtcDatetime


class ControlPointSetResponse(BaseModel):
    validated: bool
    reprojection_error: float | None

    model_config = {"from_attributes": True}


class GameDetailResponse(BaseModel):
    id: str
    name: str
    status: GameStatus
    team_a_name: str | None
    team_b_name: str | None
    created_at: UtcDatetime
    control_point_set: ControlPointSetResponse | None
    timeline_path: str | None
    quality_report_path: str | None
    video_filename: str | None = None
    video_found: bool  # false if it has been moved or deleted
    match: GameMatchResponse | None  # the official one it is of, if somebody has chosen it

    model_config = {"from_attributes": True}


class TeamResponse(BaseModel):
    team: Team  # A: the one with the lighter shirt
    name: str | None  # nobody has said it yet
    shirt: str  # #rrggbb
    shorts: str
    picture_urls: list[str]  # players of theirs, from all along the match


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
    team: Team | None  # of a player; null if it is not known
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
