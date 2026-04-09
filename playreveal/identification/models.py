"""Identification domain models — immutable."""

from __future__ import annotations

import enum

from pydantic import BaseModel, Field

from playreveal.detection.models import BoundingBox


class TeamLabel(enum.StrEnum):
    TEAM_A = "TEAM_A"
    TEAM_B = "TEAM_B"
    REFEREE = "REFEREE"
    OTHER = "OTHER"


class JerseyColor(BaseModel):
    """Dominant jersey colour expressed in HSV colour space."""

    model_config = {"frozen": True}

    h_mean: float = Field(..., ge=0.0, le=180.0)
    s_mean: float = Field(..., ge=0.0, le=255.0)
    v_mean: float = Field(..., ge=0.0, le=255.0)
    h_std: float = Field(..., ge=0.0)

    def as_array(self) -> list[float]:
        """Feature vector for K-means clustering."""
        return [self.h_mean, self.s_mean, self.v_mean]


class PlayerColorSample(BaseModel):
    model_config = {"frozen": True}

    track_id: int
    frame_idx: int
    bbox: BoundingBox
    color: JerseyColor


class TeamClusterResult(BaseModel):
    model_config = {"frozen": True}

    n_clusters: int
    cluster_centers: list[JerseyColor]
    assignments: list[int]  # cluster index per sample
    inertia: float


class TeamAssignment(BaseModel):
    model_config = {"frozen": True}

    cluster_index: int
    label: TeamLabel
