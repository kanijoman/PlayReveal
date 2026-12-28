"""Keep only the people who are in play: drop bench, coaches, table staff and crowd (#70).

The decision is per track and in time, never per frame: a player may leave the court
for a few seconds (throw-in, chase after the ball) and substitutions change who is in
play during the game. A track is in play while a centred window of its positions is
mostly inside the court polygon widened by a margin, with hysteresis (enter above one
share, leave below a lower one). The frames where a position is not known say nothing:
they go with the last one that is, and a track never placed on the court stays.
"""

from __future__ import annotations

import polars as pl

from playreveal.config import PlayFilterConfig
from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.tables import IS_BALL, in_court


def filter_in_play(
    records: pl.DataFrame, *, fps: float, config: PlayFilterConfig, court: CourtSize = OFFICIAL_COURT
) -> pl.DataFrame:
    """The *records* of the people in play, or not known to be out of it, in the same order. The ball is never filtered.

    *fps* is the effective rate of the processed stream (frame_idx counts its frames).
    """
    numbered = records.with_row_index("row")
    people = numbered.filter(~IS_BALL).sort("track_id", "frame_idx")
    known = pl.col("playing").forward_fill().backward_fill().over("track_id")
    out = people.join(
        _playing(people, max(1, round(config.window_s * fps)), config, court), on=["track_id", "frame_idx"], how="left", maintain_order="left",
    ).filter(~known)
    return numbered.join(out, on="row", how="anti", maintain_order="left").drop("row")


def _playing(people: pl.DataFrame, size: int, cfg: PlayFilterConfig, court: CourtSize) -> pl.DataFrame:
    """Whether each one is `playing` in each frame where their place is known.

    The window is of *size* frames, not of records: who comes back after some frames unseen has no record of them.
    """
    half = size // 2
    share = people.filter(pl.col("court_x_m").is_not_null()).rolling(
        "frame_idx", group_by="track_id", period=f"{2 * half + 1}i", offset=f"-{half + 1}i",
    ).agg(share=in_court(cfg.margin_m, court).mean())
    changes = pl.when(pl.col("share") >= cfg.enter_fraction).then(True).when(pl.col("share") < cfg.exit_fraction).then(False)
    return share.select("track_id", "frame_idx", playing=changes.forward_fill().over("track_id").fill_null(False))
