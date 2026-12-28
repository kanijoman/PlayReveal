"""What is said of those who are followed; what is known of them is in tables (`playreveal.tables`)."""

from __future__ import annotations

import enum

BALL_TRACK_ID = -1  # of the ball, which is detected frame by frame and not tracked


class TrackState(enum.StrEnum):
    TENTATIVE = "TENTATIVE"  # seen fewer than min_hits times
    CONFIRMED = "CONFIRMED"  # stable track
    LOST = "LOST"  # not updated recently but still alive
