"""Ball in hand vs in flight (#36).

The floor homography only holds for points on the floor. A ball at a player's hands is
where the player stands (to within an arm), so it takes the holder's court position; a
ball in the air has no floor position at all, so it is flagged and carries no velocity
instead of the false speed spikes of its floor projection. Needs calibrated positions.

Held = the ball stays inside the same player's (widened) image box long enough; a pass
that merely crosses a defender's box in the image does not qualify.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from playreveal.config import BallContactConfig
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.detection.models import DetectionClass
from playreveal.export.models import EnrichedTrackRecord


def _holder(ball: EnrichedTrackRecord, players: Sequence[EnrichedTrackRecord], margin_frac: float) -> int | None:
    """Index in *players* of the player whose widened box contains the ball centre (nearest centre)."""
    cx, cy = ball.bbox.center
    best: tuple[float, int] | None = None
    for i, p in enumerate(players):
        m = margin_frac * p.bbox.height
        if p.bbox.x_min - m <= cx <= p.bbox.x_max + m and p.bbox.y_min - m <= cy <= p.bbox.y_max + m:
            px, py = p.bbox.center
            dist = math.hypot(cx - px, cy - py)
            if best is None or dist < best[0]:
                best = (dist, i)
    return None if best is None else best[1]


def _held_flags(candidates: list[tuple[int, int | None]], min_frames: int, gap_frames: int) -> list[bool]:
    """Per ball record (in frame order): is it part of a long enough run on one player?

    *candidates* is (frame, holder track id or None). A run continues while the holder is the
    same and the frames are at most *gap_frames* apart.
    """
    flags = [False] * len(candidates)
    start = 0
    for i in range(1, len(candidates) + 1):
        broken = (i == len(candidates) or candidates[i][1] != candidates[start][1]
                  or candidates[i][0] - candidates[i - 1][0] > gap_frames)
        if broken:
            holder = candidates[start][1]
            if holder is not None and candidates[i - 1][0] - candidates[start][0] + 1 >= min_frames:
                flags[start:i] = [True] * (i - start)
            start = i
    return flags


def _frames_at_least(seconds: float, fps: float) -> int:
    """Whole frames that last at least *seconds* (float noise ignored: 0.3 s at 10 fps is 3)."""
    return max(1, math.ceil(seconds * fps - 1e-9))


def _frames_at_most(seconds: float, fps: float) -> int:
    """Whole frames that last at most *seconds*."""
    return max(1, math.floor(seconds * fps + 1e-9))


def _held_signals(
    prev: EnrichedTrackRecord | None, rec: EnrichedTrackRecord, stationary_threshold_ms: float
) -> dict[str, object]:
    """Velocity, acceleration, heading, stationary and in-court of a ball placed at its holder."""
    speed: float | None = None  # unmeasured at the first record of a contact (#144)
    accel, heading = 0.0, None
    if prev is not None and rec.timestamp_ms > prev.timestamp_ms:
        dt = (rec.timestamp_ms - prev.timestamp_ms) / 1000.0
        dx, dy = rec.court_pos.x_m - prev.court_pos.x_m, rec.court_pos.y_m - prev.court_pos.y_m
        speed = math.hypot(dx, dy) / dt
        accel = 0.0 if prev.velocity_ms is None else (speed - prev.velocity_ms) / dt
        heading = math.degrees(math.atan2(dy, dx))
    in_court = 0.0 <= rec.court_pos.x_m <= COURT_LENGTH_M and 0.0 <= rec.court_pos.y_m <= COURT_WIDTH_M
    return {"velocity_ms": speed, "acceleration_ms2": accel, "heading_deg": heading,
            "is_stationary": None if speed is None else speed < stationary_threshold_ms,
            "is_in_court": in_court}


def resolve_ball_contact(
    records: Sequence[EnrichedTrackRecord], *, fps: float, config: BallContactConfig | None = None,
    stationary_threshold_ms: float = 0.3,
) -> list[EnrichedTrackRecord]:
    """Records with the ball placed at its holder or flagged `ball_in_flight` (input order kept).

    Speed is measured inside one continuous contact only: it restarts (unknown, None) when the
    holder changes, after a hole longer than `gap_s` or after a flight.
    """
    cfg = config or BallContactConfig()
    players: dict[int, list[EnrichedTrackRecord]] = defaultdict(list)
    for r in records:
        if r.detection_class == DetectionClass.PLAYER:
            players[r.frame_idx].append(r)
    ball_idx = sorted((i for i, r in enumerate(records) if r.detection_class == DetectionClass.BALL),
                      key=lambda i: records[i].frame_idx)
    holders: list[EnrichedTrackRecord | None] = []
    for i in ball_idx:
        frame_players = players.get(records[i].frame_idx, [])
        k = _holder(records[i], frame_players, cfg.margin_frac)
        holders.append(None if k is None else frame_players[k])
    min_frames, gap_frames = _frames_at_least(cfg.min_contact_s, fps), _frames_at_most(cfg.gap_s, fps)
    candidates = [(records[i].frame_idx, h.track_id if h else None) for i, h in zip(ball_idx, holders, strict=True)]
    flags = _held_flags(candidates, min_frames, gap_frames)
    out = list(records)
    previous: EnrichedTrackRecord | None = None
    prev_holder: int | None = None
    for i, holder, held in zip(ball_idx, holders, flags, strict=True):
        if held and holder is not None:
            moved = records[i].model_copy(update={"court_pos": holder.court_pos})
            continuous = (previous is not None and prev_holder == holder.track_id
                          and moved.frame_idx - previous.frame_idx <= gap_frames)
            out[i] = moved.model_copy(update=_held_signals(previous if continuous else None, moved,
                                                           stationary_threshold_ms))
            previous, prev_holder = out[i], holder.track_id
        else:
            out[i] = records[i].model_copy(update={"ball_in_flight": True, "velocity_ms": 0.0,
                                                    "acceleration_ms2": 0.0, "is_stationary": False})
            previous, prev_holder = None, None
    return out
