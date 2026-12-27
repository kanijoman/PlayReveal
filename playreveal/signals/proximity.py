"""Who is close to whom."""

from __future__ import annotations

import numpy as np
import polars as pl

from playreveal.tables import IS_PLAYER, PROXIMITY, as_table
from playreveal.tracking.models import TrackState


def close_pairs(records: pl.DataFrame, max_distance_m: float) -> pl.DataFrame:
    """The confirmed players at no more than *max_distance_m* from each other in each frame (`tables.PROXIMITY`).

    The smaller number goes first: seen in either order, they are the same pair (#210).
    """
    placed = records.filter(
        IS_PLAYER, pl.col("track_state") == TrackState.CONFIRMED, pl.col("court_x_m").is_not_null()).sort("frame_idx", "track_id")
    frames, places = placed["frame_idx"].to_numpy(), placed.select("court_x_m", "court_y_m").to_numpy()
    pairs, apart = [np.empty((0, 2), int)], 1
    while len(first := np.flatnonzero(frames[apart:] == frames[:-apart])):  # each one with the one so many rows below
        pairs.append(np.column_stack([first, first + apart]))
        apart += 1
    one, other = np.concatenate(pairs).T
    distance = np.hypot(*(places[one] - places[other]).T)
    near = distance <= max_distance_m
    found = placed[one[near]].with_columns(
        track_id_a=pl.col("track_id"), track_id_b=placed["track_id"][other[near]], distance_m=pl.Series(distance[near]))
    return as_table(found, PROXIMITY).sort("frame_idx", "track_id_a", "track_id_b")
