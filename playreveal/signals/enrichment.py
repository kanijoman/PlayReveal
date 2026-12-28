"""From who is seen in a video to their records: where they stand on the court and how they move."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import polars as pl

from playreveal.config import MotionConfig
from playreveal.court.coordinates import VideoCourt
from playreveal.signals.motion import with_motion
from playreveal.tables import DRAFT, as_table, in_court


def enrich_video(
    tracks: pl.DataFrame, court: VideoCourt, replays: Iterable[range], *, fps: float, cfg: MotionConfig
) -> pl.DataFrame:
    """The records (`tables.DRAFT`) of everyone in the *tracks* of a video, in the same order.

    Without a court nobody has a position, nor what is derived from it. That of the ball is still the floor behind it: who
    has it is for later (`tracking.ball_state`).
    """
    frames = tracks["frame_idx"].to_numpy()
    places = court.places(frames, _feet(tracks))
    draft = tracks.with_columns(
        in_replay=pl.Series(np.isin(frames, [number for replay in replays for number in replay])),
        court_x_m=pl.Series(places[:, 0]).fill_nan(None),
        court_y_m=pl.Series(places[:, 1]).fill_nan(None),
        stretch=pl.Series(court.stretch_of(frames)).replace(-1, None),
        ball_in_flight=pl.lit(False),
        interpolated=pl.lit(False),
        holder=pl.lit(None),
    ).with_columns(is_in_court=in_court(court=court.size).fill_null(True))
    return as_table(with_motion(draft, fps, cfg), DRAFT)


def _feet(tracks: pl.DataFrame) -> np.ndarray:
    """Where each box touches the floor: the middle of its lower edge (n x 2, px with their decimals, #111)."""
    x_min, y_max, x_max = tracks.select(pl.col("x_min", "y_max", "x_max").cast(pl.Float64)).to_numpy().T
    return np.column_stack([(x_min + x_max) / 2, y_max])
