"""Where on the court is what is seen in a video: frame by frame, or with one homography for all of it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol

from playreveal.court.models import CourtPoint, HomographyMatrix
from playreveal.detection.models import BoundingBox
from playreveal.tracking.models import TrackSnapshot


class FrameCourt(Protocol):
    """The court as one frame sees it."""

    def tracks_to_court(self, snapshots: Sequence[TrackSnapshot]) -> dict[int, CourtPoint]:
        """Where each one stands, by track id; those with no place on the floor are left out."""
        ...


@dataclass(frozen=True)
class VideoCourt:
    """The court in every frame of a video where it is known."""

    frames: Mapping[int, FrameCourt]  # by frame number, in order
    cuts: frozenset[int] = frozenset()  # first frame of every shot after the first

    @cached_property
    def stretches(self) -> list[range]:
        """The frames in a row of the same shot that see the court: between two of these runs nobody can be followed."""
        runs: list[range] = []
        for number in self.frames:
            if runs and number == runs[-1].stop and number not in self.cuts:
                runs[-1] = range(runs[-1].start, number + 1)
            else:
                runs.append(range(number, number + 1))
        return runs


class CourtCoordinateTransformer:
    """Applies a HomographyMatrix to convert pixel positions to court metres."""

    def __init__(self, homography: HomographyMatrix) -> None:
        self._homography = homography

    def pixel_to_court(self, px: float, py: float) -> CourtPoint:
        """Transform a single pixel coordinate pair."""
        return self._homography.apply((px, py))

    def bbox_to_court(self, bbox: BoundingBox) -> CourtPoint:
        """Court position of a box: its foot point (bottom centre, the ground contact), unrounded."""
        return self._homography.apply(bbox.foot_point())

    def track_to_court(self, snapshot: TrackSnapshot) -> CourtPoint:
        """Transform a TrackSnapshot using its foot_point (ground contact)."""
        return self.bbox_to_court(snapshot.bbox)

    def tracks_to_court(self, snapshots: Sequence[TrackSnapshot]) -> dict[int, CourtPoint]:
        """Project every snapshot of a frame in one vectorised call, keyed by track id."""
        courts = self._homography.apply_batch([s.bbox.foot_point() for s in snapshots])
        return {s.track_id: c for s, c in zip(snapshots, courts, strict=True)}
