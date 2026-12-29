"""What is known of who each person is — immutable, no logic but that of taking rows."""

from __future__ import annotations

import enum
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, Field

from playreveal.detection.models import BoundingBox


class Team(enum.StrEnum):
    """One of the two of a match. Which club each one is, nobody says: A is the one with the lighter shirt."""

    A = "A"
    B = "B"


class TeamKit(BaseModel):
    """What a team wears in a match, as #rrggbb."""

    model_config = {"frozen": True}

    team: Team
    shirt: str
    shorts: str


class Looks(NamedTuple):
    """How some people look, one in each row (`identification.looks`)."""

    roles: np.ndarray  # n x 3: how likely it is that each is a player, a referee or somebody else (natural logarithm)
    style: np.ndarray  # n x k: those of two people who dress alike are close
    colours: np.ndarray  # n x 6: of the shirt and of the shorts (CIE Lab)
    hidden: np.ndarray  # n: the share of their box that is behind someone nearer to the camera

    def take(self, rows: np.ndarray) -> Looks:
        return Looks(*(array[rows] for array in self))

    @staticmethod
    def of_nobody(style_width: int = 0) -> Looks:
        return Looks(*(np.empty(shape, np.float16) for shape in ((0, 3), (0, style_width), (0, 6), 0)))

    @staticmethod
    def joined(several: Sequence[Looks]) -> Looks:
        """Those of the first, then those of the second..."""
        somebody = [looks for looks in several if len(looks.roles)]
        return Looks(*map(np.concatenate, zip(*somebody, strict=True))) if somebody else Looks.of_nobody()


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
