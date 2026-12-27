"""Who is close to whom."""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import combinations

from playreveal.court.models import CourtPoint
from playreveal.export.models import ProximityRecord
from playreveal.tracking.models import TrackFrame


def proximity_pairs(
    frame: TrackFrame, positions: Mapping[int, CourtPoint], max_distance_m: float
) -> list[ProximityRecord]:
    """The pairs of confirmed players of a frame at no more than *max_distance_m* from each other, the smaller number first.

    *positions* are the places on the court of those in the frame who have one, by track.
    """
    placed = [(s.track_id, positions[s.track_id])
              for s in sorted(frame.confirmed_players(), key=lambda s: s.track_id) if s.track_id in positions]
    apart = ((a, b, math.hypot(here.x_m - there.x_m, here.y_m - there.y_m))
             for (a, here), (b, there) in combinations(placed, 2))
    return [ProximityRecord(track_id_a=a, track_id_b=b, frame_idx=frame.frame_idx, timestamp_ms=frame.timestamp_ms,
                            distance_m=distance)
            for a, b, distance in apart if distance <= max_distance_m]
