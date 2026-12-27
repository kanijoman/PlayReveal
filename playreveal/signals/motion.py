"""How someone moves, from where they stand in each frame (#194).

The feet of a box jump when someone covers or uncovers them: a few tens of centimetres from one frame to the next, many
times what anybody runs. So the speed at an instant is that of the straight line that best fits where they stood
about it, and the acceleration is how that speed changes, measured the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from playreveal.config import MotionConfig, seconds_to_frames


@dataclass(frozen=True, slots=True)
class Motion:
    """At one instant. None is not known (#144): 0 would count as standing still a moment that nobody measured."""

    velocity_ms: float | None = None
    acceleration_ms2: float = 0.0  # 0 while the speed is not known
    heading_deg: float | None = None  # 0 along the court (x), 90 across it (y)
    is_stationary: bool | None = None


UNKNOWN = Motion()


def motion_of(frames: np.ndarray, places: np.ndarray, fps: float, cfg: MotionConfig) -> list[Motion]:
    """Of one person at each of *frames*, given in order, from where they stand in them (*places*, n x 2, metres)."""
    found: list[Motion] = []
    for piece in np.split(np.arange(len(frames)), _breaks(frames, places, fps, cfg)):
        found += _of_a_piece(frames[piece], places[piece], fps, cfg)
    return found


def _breaks(frames: np.ndarray, places: np.ndarray, fps: float, cfg: MotionConfig) -> np.ndarray:
    """Where the movement begins again: after too long unseen, or a step that takes the number to someone else."""
    elapsed = np.diff(frames)
    steps = np.hypot(*np.diff(places, axis=0).T)
    far = cfg.max_jump_m + cfg.max_speed_ms * elapsed / fps
    return np.flatnonzero((elapsed > seconds_to_frames(cfg.max_gap_s, fps)) | (steps > far)) + 1


def _of_a_piece(frames: np.ndarray, places: np.ndarray, fps: float, cfg: MotionConfig) -> list[Motion]:
    """Of someone seen without a break. Less than half the window is too little to tell a movement from a jump."""
    half = max(1.0, cfg.window_s * fps / 2)  # in frames
    if len(frames) < 2 or frames[-1] - frames[0] < half:
        return [UNKNOWN] * len(frames)
    velocity = _slopes(frames, places, half) * fps
    speed = np.hypot(*velocity.T)
    known = speed <= cfg.max_speed_ms  # and False where there is none
    acceleration = np.zeros(len(frames))
    acceleration[known] = np.nan_to_num(_slopes(frames[known], speed[known, None], half)[:, 0]) * fps
    heading = np.degrees(np.arctan2(velocity[:, 1], velocity[:, 0]))
    return [Motion(float(v), float(a), float(h), bool(v < cfg.stationary_ms)) if ok else UNKNOWN
            for ok, v, a, h in zip(known, speed, acceleration, heading, strict=True)]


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
