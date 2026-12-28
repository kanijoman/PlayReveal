"""The ball between two detections, marked as a guess (#104).

With whoever has it at both of them, or in a straight line on the floor from one to the other if it changes hands (#206).
"""

from __future__ import annotations

import polars as pl

from playreveal.config import Phase1Config, seconds_to_frames
from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.tables import BOX, IS_BALL, as_table, in_court
from playreveal.tracking.ball_state import with_the_holder

_GUESS_CONFIDENCE = 0.5
_ALONG = (*BOX, "court_x_m", "court_y_m")  # what goes straight from one end to the other


def interpolate_ball(
    records: pl.DataFrame, *, fps: float, cfg: Phase1Config, court: CourtSize = OFFICIAL_COURT
) -> pl.DataFrame:
    """The *records* (`tables.DRAFT`, once it is known who has the ball) and, after them, the guesses.

    There is one for every frame between two detections in a row of the same stretch, if:
      • they are no more than `ball_interp_max_gap_s` apart
      • to go from one to the other it needs no more than `ball_interp_max_speed_ms`
      • both have a court position: a ball in flight has none, there is no floor to roll on

    In the same hands at both ends, it is with that person in every frame between them. If not, it goes straight from one
    end to the other. Its box goes straight in both cases.
    """
    frames = records.unique("frame_idx", maintain_order=True).select("frame_idx", "timestamp_ms", "stretch", "in_replay")
    between = frames.sort("frame_idx").join_asof(
        _gaps(records, fps, cfg), left_on="frame_idx", right_on="first", strategy="backward"
    ).filter(pl.col("frame_idx") > pl.col("first"), pl.col("frame_idx") < pl.col("last"))
    done = (pl.col("frame_idx") - pl.col("first")) / (pl.col("last") - pl.col("first"))
    # In the same hands, what is left where their owner is not seen is unknown: over a few frames, the line measures a jump
    # of their box (#194).
    alone = pl.col("holder").is_null()
    guesses = between.with_columns(
        *(pl.col(name) + (pl.col(f"{name}_then") - pl.col(name)) * done for name in _ALONG),
        velocity_ms=pl.when(alone).then(pl.col("speed")),
        acceleration_ms2=pl.lit(0.0),
        heading_deg=pl.when(alone).then(pl.arctan2(_step("court_y_m"), _step("court_x_m")).degrees()),
        is_stationary=pl.when(alone).then(pl.col("speed") < cfg.motion.stationary_ms),
        confidence=pl.lit(_GUESS_CONFIDENCE),
        ball_in_flight=pl.lit(False),
        interpolated=pl.lit(True),
    ).with_columns(is_in_court=in_court(court=court))
    return pl.concat([records, with_the_holder(as_table(guesses, records.schema), records)])


def _step(name: str) -> pl.Expr:
    return pl.col(f"{name}_then") - pl.col(name)


def _gaps(records: pl.DataFrame, fps: float, cfg: Phase1Config) -> pl.DataFrame:
    """The gaps to fill, in order, each with the ball at its `first` frame and, ending in `_then`, at its `last`."""
    balls = records.filter(IS_BALL, pl.col("stretch").is_not_null()).sort("frame_idx").drop("timestamp_ms", "in_replay")
    after = pl.col("frame_idx", "stretch", "holder", *_ALONG).shift(-1).name.suffix("_then")
    apart = pl.col("frame_idx_then") - pl.col("frame_idx")
    distance = (_step("court_x_m") ** 2 + _step("court_y_m") ** 2).sqrt()
    return balls.with_columns(after).with_columns(speed=distance * fps / apart).filter(
        pl.col("stretch") == pl.col("stretch_then"), apart > 1, apart <= seconds_to_frames(cfg.ball_interp_max_gap_s, fps),
        pl.col("speed") <= cfg.ball_interp_max_speed_ms,
    ).rename({"frame_idx": "first", "frame_idx_then": "last"}).drop("stretch").with_columns(
        holder=pl.when(pl.col("holder") == pl.col("holder_then")).then(pl.col("holder")))
