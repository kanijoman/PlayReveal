"""Ball in hand vs in flight (#36).

The floor homography only holds for points on the floor. A ball at a player's hands is
where the player stands (to within an arm), so it takes the holder's court position and moves like
them; a ball in the air has no floor position at all, so it is flagged and carries neither a position
nor a speed instead of those of its floor projection. Needs calibrated positions.

Held = the ball stays inside the same player's (widened) image box long enough; a pass
that merely crosses a defender's box in the image does not qualify.
"""

from __future__ import annotations

import math

import polars as pl

from playreveal.config import BallContactConfig, seconds_to_frames
from playreveal.tables import BOX, IS_BALL, IS_PLAYER, as_table

_HIS = "_of_player"  # what the columns of a player end in, next to those of the ball
_OF_THE_HOLDER = ("court_x_m", "court_y_m", "is_in_court", "velocity_ms", "acceleration_ms2", "heading_deg", "is_stationary")


def resolve_ball_contact(records: pl.DataFrame, *, fps: float, config: BallContactConfig) -> pl.DataFrame:
    """The *records* (`tables.DRAFT`) with the ball where its `holder` is, moving like them, or `ball_in_flight`.

    In the same order. Only where the court is seen, and each stretch on its own: nobody has the ball from one shot to the
    next (#20).
    """
    numbered = records.with_row_index("row")
    balls = numbered.filter(IS_BALL, pl.col("stretch").is_not_null()).drop("holder").sort("frame_idx")
    held = _long_enough(balls.join(_nearest_player(balls, records, config.margin_frac), on="row", how="left"), fps, config)
    nowhere = held.with_columns(
        pl.lit(None).alias(name) for name in _OF_THE_HOLDER
    ).with_columns(is_in_court=pl.lit(True), acceleration_ms2=pl.lit(0.0), ball_in_flight=pl.col("holder").is_null())
    resolved = with_the_holder(as_table(nowhere, numbered.schema), records)
    others = numbered.join(balls, on="row", how="anti")
    return pl.concat([others, resolved]).sort("row").drop("row")


def with_the_holder(balls: pl.DataFrame, records: pl.DataFrame) -> pl.DataFrame:
    """The *balls* exactly where their `holder` stands, moving like them; as they are if they have none, or nobody knows
    where that player is in that frame."""
    theirs = records.filter(IS_PLAYER, pl.col("court_x_m").is_not_null()).select(
        "frame_idx", holder="track_id", theirs=pl.struct(_OF_THE_HOLDER))
    known = pl.col("theirs").is_not_null()
    return balls.join(theirs, on=["frame_idx", "holder"], how="left", maintain_order="left").with_columns(
        pl.when(known).then(pl.col("theirs").struct.field(name)).otherwise(pl.col(name)).alias(name) for name in _OF_THE_HOLDER
    ).drop("theirs")


def _nearest_player(balls: pl.DataFrame, records: pl.DataFrame, margin_frac: float) -> pl.DataFrame:
    """The `holder` that each row of the *balls* would have: the player whose widened box has it inside, the one whose
    middle is the nearest if there are several. Only the rows with one."""
    players = records.filter(IS_PLAYER).select("frame_idx", "track_id", pl.col(BOX).name.suffix(_HIS))
    margin = margin_frac * (pl.col(f"y_max{_HIS}") - pl.col(f"y_min{_HIS}"))
    inside = [_middle(axis).is_between(pl.col(f"{axis}_min{_HIS}") - margin, pl.col(f"{axis}_max{_HIS}") + margin) for axis in "xy"]
    distance = pl.sum_horizontal((_middle(axis) - _middle(axis, _HIS)) ** 2 for axis in "xy")
    near = balls.select("row", "frame_idx", *BOX).join(players, on="frame_idx", maintain_order="left_right").filter(*inside)
    return near.sort("row", distance, maintain_order=True).unique("row", keep="first").select("row", holder="track_id")


def _middle(axis: str, of: str = "") -> pl.Expr:
    return (pl.col(f"{axis}_min{of}") + pl.col(f"{axis}_max{of}")) / 2


def _long_enough(balls: pl.DataFrame, fps: float, cfg: BallContactConfig) -> pl.DataFrame:
    """The *balls*, in the order of their frames, without the holders who do not have it for long enough.

    It goes on while the holder is the same and it is not unseen for too long.
    """
    at_least = max(1, math.ceil(cfg.min_contact_s * fps - 1e-9))  # whole frames (float noise ignored: 0.3 s at 10 fps is 3)
    goes_on = (pl.col("holder").eq_missing(pl.col("holder").shift()) & (pl.col("stretch") == pl.col("stretch").shift())
               & (pl.col("frame_idx").diff() <= seconds_to_frames(cfg.gap_s, fps))).fill_null(False)
    lasts = pl.col("frame_idx").max() - pl.col("frame_idx").min() + 1
    return balls.with_columns(run=(~goes_on).cum_sum()).with_columns(
        holder=pl.when(lasts.over("run") >= at_least).then(pl.col("holder"))).drop("run")
