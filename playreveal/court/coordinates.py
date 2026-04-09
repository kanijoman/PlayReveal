"""Court coordinate transformer: converts pixel positions to court metres.

Single responsibility: apply a pre-computed homography to track snapshots.
"""

from __future__ import annotations

from playreveal.court.models import CourtPoint, HomographyMatrix
from playreveal.tracking.models import TrackSnapshot


class CourtCoordinateTransformer:
    """Applies a HomographyMatrix to convert pixel positions to court metres."""

    def __init__(self, homography: HomographyMatrix) -> None:
        self._homography = homography

    def pixel_to_court(self, px: int, py: int) -> CourtPoint:
        """Transform a single pixel coordinate pair."""
        return self._homography.apply((px, py))

    def track_to_court(self, snapshot: TrackSnapshot) -> CourtPoint:
        """Transform a TrackSnapshot using its foot_point (ground contact).

        The foot_point is the bottom-centre of the bounding box, which is
        the closest approximation to the player's position on the court plane.
        """
        fx, fy = snapshot.bbox.foot_point()
        return self._homography.apply((int(fx), int(fy)))
