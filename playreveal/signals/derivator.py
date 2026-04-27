"""Signal derivator: computes kinetic signals from court-space trajectories.

All operations are pure functions over sequences of CourtPoint values.
No I/O, no external state — maximally testable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from playreveal.court.coordinates import CourtCoordinateTransformer
from playreveal.court.models import CourtPoint
from playreveal.tracking.models import TrackFrame


@dataclass(frozen=True)
class DerivedSignal:
    track_id: int
    frame_idx: int
    velocity_ms: float  # metres per second
    acceleration_ms2: float  # metres per second squared
    heading_deg: float  # direction of movement in degrees (0=right, 90=up)
    is_stationary: bool


@dataclass(frozen=True)
class ProximityPair:
    track_id_a: int
    track_id_b: int
    frame_idx: int
    distance_m: float


class SignalDerivator:
    """Derives velocity, acceleration and proximity from court-space positions.

    Operates on a sliding window: needs the current and previous positions.
    All thresholds come from the constructor — no magic numbers in methods.
    """

    def __init__(
        self,
        fps: float,
        stationary_threshold_ms: float = 0.3,
        max_gap_frames: int = 10,
    ) -> None:
        self._fps = fps
        self._threshold = stationary_threshold_ms
        self._max_gap_frames = max_gap_frames
        # Internal state: previous positions, velocities, and frame indices per track_id
        self._prev_positions: dict[int, CourtPoint] = {}
        self._prev_velocities: dict[int, float] = {}
        self._prev_frame_indices: dict[int, int] = {}

    def reset(self) -> None:
        """Clear state between videos."""
        self._prev_positions.clear()
        self._prev_velocities.clear()
        self._prev_frame_indices.clear()

    def update(self, track_id: int, frame_idx: int, position: CourtPoint) -> DerivedSignal:
        """Compute signal for one track at one frame using the rolling state.

        Uses the actual elapsed frames since the last detection to compute dt,
        so velocity is correct even when a track reappears after an occlusion gap.
        If the gap exceeds *max_gap_frames* the velocity and acceleration are
        reset to 0 to avoid phantom speed spikes.
        """
        nominal_dt = 1.0 / self._fps
        prev = self._prev_positions.get(track_id)
        prev_frame = self._prev_frame_indices.get(track_id)

        if prev is None or prev_frame is None:
            velocity = 0.0
            heading = 0.0
            reset_accel = True
        else:
            gap = frame_idx - prev_frame
            if gap <= 0 or gap > self._max_gap_frames:
                # Occlusion restart: do not extrapolate velocity across a long gap
                velocity = 0.0
                heading = 0.0
                reset_accel = True
            else:
                real_dt = gap / self._fps
                dx = position.x_m - prev.x_m
                dy = position.y_m - prev.y_m
                velocity = math.sqrt(dx**2 + dy**2) / real_dt
                heading = math.degrees(math.atan2(dy, dx))
                reset_accel = False

        if reset_accel:
            prev_vel = velocity  # acceleration = 0 on reset
        else:
            prev_vel = self._prev_velocities.get(track_id, velocity)
        acceleration = (velocity - prev_vel) / nominal_dt

        self._prev_positions[track_id] = position
        self._prev_velocities[track_id] = velocity
        self._prev_frame_indices[track_id] = frame_idx

        return DerivedSignal(
            track_id=track_id,
            frame_idx=frame_idx,
            velocity_ms=velocity,
            acceleration_ms2=acceleration,
            heading_deg=heading,
            is_stationary=velocity < self._threshold,
        )

    def proximity_pairs(
        self,
        track_frame: TrackFrame,
        transformer: CourtCoordinateTransformer,
        max_distance_m: float = 4.0,
    ) -> list[ProximityPair]:
        """Return all pairs of confirmed players within max_distance_m."""
        players = track_frame.confirmed_players()
        if len(players) < 2:
            return []
        court_positions = {snap.track_id: transformer.track_to_court(snap) for snap in players}
        pairs: list[ProximityPair] = []
        ids = list(court_positions.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                id_a, id_b = ids[i], ids[j]
                pos_a, pos_b = court_positions[id_a], court_positions[id_b]
                dist = math.sqrt((pos_a.x_m - pos_b.x_m) ** 2 + (pos_a.y_m - pos_b.y_m) ** 2)
                if dist <= max_distance_m:
                    pairs.append(
                        ProximityPair(
                            track_id_a=id_a,
                            track_id_b=id_b,
                            frame_idx=track_frame.frame_idx,
                            distance_m=dist,
                        )
                    )
        return pairs
