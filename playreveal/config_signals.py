"""Thresholds of what is told of those who are followed: how they move, who has the ball and who is in play.

Part of `playreveal.config`, which gathers and re-exports it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class MotionConfig(BaseModel):
    """How someone moves, from where they stand in each frame (playreveal/signals/motion.py, #194)."""

    model_config = {"frozen": True}

    # The speed at an instant is that of the straight line that best fits the places of this long about it. From one
    # frame to the next, a third of the distance were jumps of the box, whose feet someone covers or uncovers.
    # In simulated movements with the tremble of three videos, 1 s leaves 0.17 m/s of error and takes 0.1 m/s off the
    # sprints. There is no GPS to compare with.
    window_s: float = Field(1.0, gt=0.0)
    # Someone unseen for longer than this begins again: an occlusion, not a sprint.
    max_gap_s: float = Field(0.4, gt=0.0)
    # Nobody runs faster on a court: it is not the speed of a person, and is left unknown.
    max_speed_ms: float = Field(10.0, gt=0.0)
    # A step this much longer than what can be run meanwhile: the number has gone to another person.
    max_jump_m: float = Field(3.0, gt=0.0)
    # Slower than this is standing still.
    stationary_ms: float = Field(0.3, ge=0.0)


class BallContactConfig(BaseModel):
    """When the ball counts as in a player's hands (playreveal/tracking/ball_state.py, #36)."""

    model_config = {"frozen": True}

    # The holder's box is widened by this fraction of its height around the ball (hands reach out).
    margin_frac: float = Field(0.1, ge=0.0)
    # The ball must stay on the same player this long: a pass crossing a defender's box in the
    # image overlaps it for a few frames only. Shorter gaps (hands hide the ball) do not break it.
    min_contact_s: float = Field(0.3, gt=0.0)
    gap_s: float = Field(0.2, ge=0.0)


class PlayFilterConfig(BaseModel):
    """Which tracked people are in play (playreveal/tracking/play_filter.py, #70)."""

    model_config = {"frozen": True}

    # The court polygon is widened by this margin (m): runs along the sideline, throw-ins and
    # chases after the ball leave the lines. Bench, table and crowd stay further out.
    margin_m: float = Field(2.0, ge=0.0)
    # Decision window (centred, s): a track enters play when this share of it is on the court
    # and leaves when it falls below the lower share; two thresholds avoid flicker (hysteresis).
    window_s: float = Field(3.0, gt=0.0)
    enter_fraction: float = Field(0.6, gt=0.0, le=1.0)
    exit_fraction: float = Field(0.3, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> PlayFilterConfig:
        if self.exit_fraction > self.enter_fraction:
            raise ValueError(f"exit_fraction {self.exit_fraction} above enter_fraction {self.enter_fraction}")
        return self
