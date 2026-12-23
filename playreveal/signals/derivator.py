"""Signal derivator: computes kinetic signals from court-space trajectories.

All operations are pure functions over sequences of CourtPoint values.
No I/O, no external state — maximally testable.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from playreveal.config import seconds_to_frames
from playreveal.court.models import CourtPoint
from playreveal.tracking.models import TrackFrame

if TYPE_CHECKING:
    from playreveal.config import Phase1Config


@dataclass(frozen=True)
class DerivedSignal:
    track_id: int
    frame_idx: int
    # None = not measured (first record of a track or restart after an occlusion gap): a speed
    # of 0 would bias averages and count as standing still an instant nobody observed (#144).
    velocity_ms: float | None  # metres per second
    acceleration_ms2: float  # metres per second squared (0 while the speed is unknown)
    heading_deg: float | None  # direction of movement in degrees (0=right, 90=up)
    is_stationary: bool | None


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

    @classmethod
    def from_config(cls, config: Phase1Config, fps: float) -> SignalDerivator:
        """Derivator with the thresholds of *config*; the occlusion limit is in seconds, fps-relative."""
        return cls(
            fps=fps,
            stationary_threshold_ms=config.stationary_threshold_ms,
            max_gap_frames=seconds_to_frames(config.signal_max_gap_s, fps),
        )

    def reset(self) -> None:
        """Forget where everyone was: another video, or another shot."""
        self._prev_positions.clear()
        self._prev_velocities.clear()
        self._prev_frame_indices.clear()

    def update(self, track_id: int, frame_idx: int, position: CourtPoint | None) -> DerivedSignal:
        """Compute signal for one track at one frame using the rolling state.

        Uses the actual elapsed frames since the last detection to compute dt,
        so velocity is correct even when a track reappears after an occlusion gap.
        If the gap exceeds *max_gap_frames* the velocity, heading and stationary flag are
        unknown (None) and the acceleration is 0, to avoid phantom speed spikes.
        A record with a known speed has all three. A frame without a position is like one in
        which the track is not seen.
        """
        if position is None:
            return DerivedSignal(track_id, frame_idx, None, 0.0, None, None)
        prev = self._prev_positions.get(track_id)
        prev_frame = self._prev_frame_indices.get(track_id)
        acceleration = 0.0

        gap = frame_idx - prev_frame if prev_frame is not None else 0
        if prev is None or gap <= 0 or gap > self._max_gap_frames:
            # First record of the track or an occlusion restart: the speed is unknown, so it
            # cannot be the reference of the next acceleration.
            velocity = None
            heading = None
            self._prev_velocities.pop(track_id, None)
        else:
            real_dt = gap / self._fps
            dx = position.x_m - prev.x_m
            dy = position.y_m - prev.y_m
            velocity = math.sqrt(dx**2 + dy**2) / real_dt
            heading = math.degrees(math.atan2(dy, dx))
            prev_vel = self._prev_velocities.get(track_id)
            if prev_vel is not None:
                acceleration = (velocity - prev_vel) / real_dt
            self._prev_velocities[track_id] = velocity

        self._prev_positions[track_id] = position
        self._prev_frame_indices[track_id] = frame_idx

        return DerivedSignal(
            track_id=track_id,
            frame_idx=frame_idx,
            velocity_ms=velocity,
            acceleration_ms2=acceleration,
            heading_deg=heading,
            is_stationary=None if velocity is None else velocity < self._threshold,
        )

    def proximity_pairs(
        self,
        track_frame: TrackFrame,
        court_positions: Mapping[int, CourtPoint],
        max_distance_m: float = 4.0,
    ) -> list[ProximityPair]:
        """Return all pairs of confirmed players within max_distance_m.

        *court_positions* are the court points already projected for this frame (by track id).
        """
        players = [s for s in track_frame.confirmed_players() if s.track_id in court_positions]
        if len(players) < 2:
            return []
        court_positions = {s.track_id: court_positions[s.track_id] for s in players}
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
