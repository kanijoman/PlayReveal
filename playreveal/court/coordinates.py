"""Court coordinate transformer: converts pixel positions to court metres.

Single responsibility: apply a pre-computed homography to track snapshots.
"""

from __future__ import annotations

from collections.abc import Sequence

from playreveal.court.models import CourtPoint, HomographyMatrix
from playreveal.detection.models import BoundingBox
from playreveal.tracking.models import TrackSnapshot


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
