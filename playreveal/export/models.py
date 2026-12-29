"""Export domain models — the canonical output of Phase 1."""

from __future__ import annotations

from datetime import datetime

import polars as pl
from pydantic import BaseModel, Field

from playreveal.detection.models import DetectionClass
from playreveal.identification.models import Team, TeamKit


class Replay(BaseModel):
    """Frames in a row that show what had already been on air: a replay or several, with the graphics around them (#19)."""

    model_config = {"frozen": True}

    first_frame_idx: int
    last_frame_idx: int  # included
    start_ms: float
    end_ms: float  # when its last frame is on air

    @property
    def frames(self) -> range:
        return range(self.first_frame_idx, self.last_frame_idx + 1)


class TrackSummary(BaseModel):
    """Someone, or the ball, for as long as they are followed under the same number."""

    model_config = {"frozen": True}

    track_id: int
    detection_class: DetectionClass
    team: Team | None = None  # of a player, if it is known
    first_timestamp_ms: float
    frame_count: int
    avg_velocity_ms: float | None  # of the speeds measured (m/s); None if none was, never 0


class ProximityStretch(BaseModel):
    """Two people close to each other for a while."""

    model_config = {"frozen": True}

    track_id_a: int
    track_id_b: int
    start_ms: float
    end_ms: float
    min_distance_m: float


class TimelineSummary(BaseModel):
    """What is listed of a timeline, in order of time and without its replays (#118)."""

    tracks: list[TrackSummary]
    proximity: list[ProximityStretch]
    teams: list[TeamKit] = []  # none if they could not be told apart


class GameTimeline(BaseModel):
    """Top-level output artifact of Phase 1. In a file, each of the two tables has its own, next to the JSON with the rest."""

    model_config = {"frozen": True, "arbitrary_types_allowed": True}

    video_path: str
    processed_at: datetime
    fps: float
    total_frames: int
    # What the court measures (#191): the positions are metres on it, from its corner. None: there are no positions, or
    # the file is from before it was measured.
    court_length_m: float | None = None
    court_width_m: float | None = None
    # In order. What is seen in them stays among the records, `in_replay`, with no position nor speed: it is not live play,
    # and whoever counts anything must leave it out.
    replays: list[Replay]
    teams: list[TeamKit] = []  # what each one wears; none if they could not be told apart
    records: pl.DataFrame = Field(exclude=True, repr=False)  # `tables.RECORDS`, in the order of the frames
    proximity: pl.DataFrame = Field(exclude=True, repr=False)  # `tables.PROXIMITY`, too

    @property
    def replay_frames(self) -> int:
        """How many there are in all the replays."""
        return sum(len(replay.frames) for replay in self.replays)

    @property
    def live_frames(self) -> int:
        return self.total_frames - self.replay_frames
