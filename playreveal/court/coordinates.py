"""Where on the court is what is seen in a video, whose camera moves or stays still."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from playreveal.court.models import OFFICIAL_COURT, CourtSize, HomographyMatrix

# From n pixels (n x 2), each of its own frame (n numbers), to where on the court they are (n x 2, m): NaN if nowhere.
Placing = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _nowhere(frames: np.ndarray, _pixels: np.ndarray) -> np.ndarray:
    return np.full((len(frames), 2), np.nan)


@dataclass(frozen=True, eq=False)
class VideoCourt:
    """The court in the frames of a video where it is known; by default, in none."""

    frames: np.ndarray = field(default_factory=lambda: np.empty(0, int))  # their numbers, in order
    place: Placing = _nowhere  # of what is seen in them
    cuts: frozenset[int] = frozenset()  # first frame of every shot after the first
    size: CourtSize = OFFICIAL_COURT

    def places(self, frames: np.ndarray, pixels: np.ndarray) -> np.ndarray:
        """Where on the court (n x 2, m) is what touches the floor at each of those *pixels*, each of its own frame.

        NaN in the frames where the court is not known, and for what is not on the floor.
        """
        found, known = _nowhere(frames, pixels), np.isin(frames, self.frames)
        found[known] = self.place(frames[known], pixels[known])
        return found

    @cached_property
    def stretches(self) -> list[range]:
        """The frames in a row of the same shot that see the court: between two of these runs nobody can be followed."""
        begins = np.isin(self.frames, list(self.cuts)) | (np.diff(self.frames, prepend=self.frames[:1]) > 1)
        runs = np.split(self.frames, np.flatnonzero(begins[1:]) + 1)
        return [range(int(run[0]), int(run[-1]) + 1) for run in runs if len(run)]

    def stretch_of(self, frames: np.ndarray) -> np.ndarray:
        """Which of the stretches each of those *frames* is of, by its place among them; -1 if it does not see the court."""
        which = np.searchsorted([run.start for run in self.stretches], frames, side="right") - 1
        return np.where(np.isin(frames, self.frames), which, -1)

    def without(self, runs: Iterable[range]) -> VideoCourt:
        """The same, as if the court were not known in the frames of those *runs*."""
        left_out = np.isin(self.frames, [number for run in runs for number in run])
        return replace(self, frames=self.frames[~left_out])


def still_court(homography: HomographyMatrix, frames: int, cuts: frozenset[int] = frozenset()) -> VideoCourt:
    """The court in all the *frames* of a video whose camera does not move."""
    return VideoCourt(np.arange(frames), lambda _, pixels: homography.apply(pixels), cuts)
