"""Thresholds of what the production of a broadcast adds to the match: its replays (see `playreveal.config`)."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field, PositiveInt, model_validator


class ReplayConfig(BaseModel):
    """Which shots are replays (playreveal/broadcast, #19): those that show again, in order, what an earlier one did.

    Measured on two whole matches, 185 shots that are replays and 89 that are live
    (docs/evaluaciones/2026-12-27_repeticiones.md).
    """

    model_config = {"frozen": True}

    # A small picture is kept every so many seconds (at 0.12 a replay was lost), and one in so many of a shot is looked
    # for in the earlier ones.
    picture_every_s: float = Field(0.08, gt=0.0)
    look_every: int = Field(3, gt=0)
    # What changes from one picture to another is the share of its pixels that differ by more than these grey levels.
    changed_levels: int = Field(20, gt=0, lt=255)
    # In a free throw next to nothing does, so it is measured against what the picture changes by itself in this time.
    # One that changes less than this share shows a still hall, which is always the same: it is not looked for.
    own_change_s: float = Field(0.5, gt=0.0)
    min_own_change: float = Field(0.003, gt=0.0, lt=1.0)
    # The pictures of a replay follow those of the play from so much slower to so much faster (0.5 to 1.5 in the two
    # matches): so many in a row at least, each changed less than the first of these (times what it changes by itself)
    # and all of them, on average, less than the second. Replays give 0.02-0.26 on average, and what live play has in
    # common with itself by chance, 0.25-0.48.
    speeds: tuple[float, float] = (0.3, 1.8)
    min_chain: int = Field(3, ge=2)
    max_change: float = Field(0.6, gt=0.0, lt=1.0)
    max_mean_change: float = Field(0.3, gt=0.0, lt=1.0)
    # The share of a shot seen before that makes it a replay. No live shot had any; replays, from 0.2 up, because the
    # play of some was hidden in part by another replay.
    min_share: float = Field(0.1, gt=0.0, le=1.0)
    # Shorter shots (s) are the pieces of a wipe: they go with the replay next to them, if there is one.
    min_shot_s: float = Field(1.0, gt=0.0)
    # The burnt-in graphics, which a replay does not have, are looked for in pictures of all the video: one every so
    # many seconds, further apart if they were more than these. The clock and the points change and are not found:
    # holes of up to so many small pixels, across and down, are filled (without it, four nearly still shots were lost).
    graphics_every_s: float = Field(1.0, gt=0.0)
    graphics_views: int = Field(120, ge=2)
    graphics_gap: tuple[PositiveInt, PositiveInt] = (9, 3)

    @model_validator(mode="after")
    def _from_slower_to_faster(self) -> ReplayConfig:
        if not 0 < self.speeds[0] <= self.speeds[1] < math.inf:
            raise ValueError(f"speeds {self.speeds} do not go from a slower to a faster one")
        return self
