"""How someone moves, from where they stand in each frame (#194).

The feet of a box jump when someone covers or uncovers them: a few tens of centimetres from one frame to the next, many
times what anybody runs. So the speed at an instant is that of the straight line that best fits where they stood
about it, and the acceleration is how that speed changes, measured the same way.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import polars as pl

from playreveal.config import MotionConfig, seconds_to_frames
from playreveal.tracking.models import BALL_TRACK_ID


def with_motion(records: pl.DataFrame, fps: float, cfg: MotionConfig) -> pl.DataFrame:
    """The *records* with the movement of everyone who has a place, each on their own in each stretch (`tables.DRAFT`).

    Across a cut nobody goes from where they were (#20). Not the ball: in the air its projection on the floor says
    nothing, and in someone's hands it moves like them (#36).
    """
    placed = pl.col("court_x_m").is_not_null() & (pl.col("track_id") != BALL_TRACK_ID)
    walks = records.with_row_index("row").filter(placed).sort("track_id", "stretch", "frame_idx")
    frames, places = walks["frame_idx"].to_numpy(), walks.select("court_x_m", "court_y_m").to_numpy().astype(float)
    another = np.diff(walks.select(pl.struct("track_id", "stretch").rle_id()).to_series().to_numpy()) != 0
    begins = np.flatnonzero(another | _breaks(frames, places, fps, cfg)) + 1
    how = np.full((records.height, 3), np.nan)  # speed, acceleration and heading
    how[:, 1] = 0.0
    rows = walks["row"].to_numpy()
    for first, end in pairwise([0, *begins.tolist(), len(frames)]):
        how[rows[first:end]] = _of_a_piece(frames[first:end], places[first:end], fps, cfg)
    found = pl.DataFrame(how, schema=dict.fromkeys(("velocity_ms", "acceleration_ms2", "heading_deg"), pl.Float32)).fill_nan(None)
    return records.with_columns(*found, is_stationary=found["velocity_ms"] < cfg.stationary_ms)


def _breaks(frames: np.ndarray, places: np.ndarray, fps: float, cfg: MotionConfig) -> np.ndarray:
    """After which rows the movement begins again: too long unseen, or a step that takes the number to someone else."""
    elapsed = np.diff(frames)
    steps = np.hypot(*np.diff(places, axis=0).T)
    far = cfg.max_jump_m + cfg.max_speed_ms * elapsed / fps
    return np.asarray((elapsed > seconds_to_frames(cfg.max_gap_s, fps)) | (steps > far))


def _of_a_piece(frames: np.ndarray, places: np.ndarray, fps: float, cfg: MotionConfig) -> np.ndarray:
    """The speed, the acceleration and the heading of someone seen without a break, in each frame; NaN if not known.

    Less than half the window is too little to tell a movement from a jump.
    """
    how = np.column_stack([np.full(len(frames), np.nan), np.zeros(len(frames)), np.full(len(frames), np.nan)])
    half = max(1.0, cfg.window_s * fps / 2)  # in frames
    if len(frames) < 2 or frames[-1] - frames[0] < half:
        return how
    velocity = _slopes(frames, places, half) * fps
    speed = np.hypot(*velocity.T)
    known = speed <= cfg.max_speed_ms  # and False where there is none
    how[known, 0] = speed[known]
    how[known, 1] = np.nan_to_num(_slopes(frames[known], speed[known, None], half)[:, 0]) * fps
    how[known, 2] = np.degrees(np.arctan2(velocity[known, 1], velocity[known, 0]))
    return how


def _slopes(frames: np.ndarray, values: np.ndarray, half: float) -> np.ndarray:
    """Of the straight line that best fits, about each frame, the *values* (a column each) at no more than *half* from it.

    NaN where there is a single one. Sums that run along the piece give all the windows at once.
    """
    first, last = np.searchsorted(frames, frames - half), np.searchsorted(frames, frames + half, side="right")
    at = (frames - frames[:1]).astype(float)[:, None]

    def over_the_window(terms: np.ndarray) -> np.ndarray:
        sums = np.vstack([np.zeros(terms.shape[1]), np.cumsum(terms, axis=0)])
        inside: np.ndarray = sums[last] - sums[first]
        return inside

    count = (last - first)[:, None]
    sum_at, sum_values = over_the_window(at), over_the_window(values)
    together = count * over_the_window(at * values) - sum_at * sum_values
    spread = count * over_the_window(at * at) - sum_at**2
    slopes = np.full(values.shape, np.nan)
    np.divide(together, spread, out=slopes, where=count > 1)
    return slopes
