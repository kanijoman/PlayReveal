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


def _speed(a: EnrichedTrackRecord, b: EnrichedTrackRecord) -> float:
    dt = (b.timestamp_ms - a.timestamp_ms) / 1000.0
    dist = math.hypot(b.court_pos.x_m - a.court_pos.x_m, b.court_pos.y_m - a.court_pos.y_m)
    return dist / dt if dt > 0 else 0.0


def resolve_ball_contact(
    records: Sequence[EnrichedTrackRecord], *, fps: float, config: BallContactConfig | None = None
) -> list[EnrichedTrackRecord]:
    """Records with the ball placed at its holder or flagged `ball_in_flight` (input order kept)."""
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
    flags = _held_flags([(records[i].frame_idx, h.track_id if h else None) for i, h in zip(ball_idx, holders, strict=True)],
                        max(1, round(cfg.min_contact_s * fps)), max(1, round(cfg.gap_s * fps)))
    out = list(records)
    previous: EnrichedTrackRecord | None = None
    for i, holder, held in zip(ball_idx, holders, flags, strict=True):
        if held and holder is not None:
            moved = records[i].model_copy(update={"court_pos": holder.court_pos})
            speed = _speed(previous, moved) if previous is not None else 0.0
            accel = ((speed - previous.velocity_ms) / ((moved.timestamp_ms - previous.timestamp_ms) / 1000.0)
                     if previous is not None and moved.timestamp_ms > previous.timestamp_ms else 0.0)
            out[i] = moved.model_copy(update={"velocity_ms": speed, "acceleration_ms2": accel})
            previous = out[i]
        else:
            out[i] = records[i].model_copy(update={"ball_in_flight": True, "velocity_ms": 0.0,
                                                    "acceleration_ms2": 0.0, "is_stationary": False})
            previous = None
    return out
