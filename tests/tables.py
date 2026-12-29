"""The tables of `playreveal.tables` in the tests, written row by row: each one says what matters in it, and the rest is
that of a confirmed player, live, who stands still on the court."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from types import SimpleNamespace

import polars as pl

from playreveal.detection.models import DetectionClass
from playreveal.export.models import GameTimeline, Replay
from playreveal.tables import BOX, DETECTIONS, DRAFT, IDENTIFIED, PROXIMITY, RECORDS, TRACKS
from playreveal.tracking.models import BALL_TRACK_ID, TrackState

Row = dict[str, object]
UNKNOWN = {"velocity_ms": None, "acceleration_ms2": 0.0, "heading_deg": None, "is_stationary": None}


def found(frame: int, x: float, y: float = 200.0, what: DetectionClass = DetectionClass.PLAYER, confidence: float = 0.9) -> Row:
    """What the detector says of a frame: something 60 x 120 px (the ball, 20 x 20) with its top left corner there."""
    width, height = (20, 20) if what is DetectionClass.BALL else (60, 120)
    box = dict(zip(BOX, (x, y, x + width, y + height), strict=True))
    return {"frame_idx": frame, "detection_class": what, "confidence": confidence, **box}


def detections(rows: Iterable[Row]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=DETECTIONS)


def rec(
    track_id: int = 1, frame: int = 0, place: tuple[float, float] | None = (5.0, 5.0), *,
    box: tuple[float, float, float, float] = (100.0, 100.0, 160.0, 280.0), **fields: object,
) -> Row:
    """Someone in a frame of a video of 25 a second. In a *place* of the court, in metres; None is not known."""
    x_m, y_m = place or (None, None)
    row: Row = {
        "track_id": track_id, "frame_idx": frame, "timestamp_ms": 40.0 * frame, "detection_class": DetectionClass.PLAYER,
        "track_state": TrackState.CONFIRMED, "team": None, "confidence": 0.9, **dict(zip(BOX, box, strict=True)), "in_replay": False,
        "court_x_m": x_m, "court_y_m": y_m, "velocity_ms": 0.0, "acceleration_ms2": 0.0, "heading_deg": 0.0,
        "is_stationary": True, "is_in_court": True, "ball_in_flight": False, "interpolated": False, "stretch": 0, "holder": None,
    }
    assert fields.keys() <= row.keys(), fields.keys() - row.keys()
    return row | fields


def ball(frame: int, centre: tuple[float, float], place: tuple[float, float] | None = (3.0, 3.0), **fields: object) -> Row:
    """The ball in a frame, 20 px wide, about that *centre*. Its *place* is that of the floor behind it."""
    x, y = centre
    return rec(BALL_TRACK_ID, frame, place, box=(x - 10, y - 10, x + 10, y + 10), detection_class=DetectionClass.BALL, **fields)


def followed(rows: Iterable[Row]) -> pl.DataFrame:
    """Those who are followed, before it is known who they are: `look`, which of the looks taken of people is of them."""
    full = [rec(**{key: value for key, value in row.items() if key not in ("look", "track_id", "frame_idx")},  # type: ignore[arg-type]
                track_id=row["track_id"], frame=row["frame_idx"]) | {"look": row.get("look")} for row in rows]
    return pl.DataFrame([{name: row[name] for name in TRACKS.names()} for row in full], schema=TRACKS)


def tracks(rows: Iterable[Row]) -> pl.DataFrame:
    """Those who are followed, before it is known where they stand."""
    return draft(rows).select(IDENTIFIED.names())


def draft(rows: Iterable[Row]) -> pl.DataFrame:
    """The records while they are put together."""
    return pl.DataFrame(list(rows), schema=DRAFT)


def records(rows: Iterable[Row]) -> pl.DataFrame:
    return draft(rows).select(RECORDS.names())


def close(a: int, b: int, frame: int, distance_m: float = 2.0, **fields: object) -> Row:
    """Two players near each other in a frame of a video of 25 a second."""
    return {"frame_idx": frame, "timestamp_ms": 40.0 * frame, "track_id_a": a, "track_id_b": b, "distance_m": distance_m, **fields}


def pairs(rows: Iterable[Row]) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=PROXIMITY)


def timeline(
    seen: Iterable[Row] = (), near: Iterable[Row] = (), *, total_frames: int = 50, replays: Iterable[range] = (), **fields: object,
) -> GameTimeline:
    """The analysis of a video of 25 frames a second. Whoever is seen in one of its *replays* is marked so."""
    shown = list(replays)
    found = {
        "video_path": "match.mp4", "processed_at": datetime(2026, 12, 28, tzinfo=UTC), "fps": 25.0, "total_frames": total_frames,
        "replays": [Replay(first_frame_idx=r[0], last_frame_idx=r[-1], start_ms=40.0 * r[0], end_ms=40.0 * r[-1]) for r in shown],
        "records": records(row | {"in_replay": any(row["frame_idx"] in replay for replay in shown)} for row in seen),
        "proximity": pairs(near),
    }
    return GameTimeline(**(found | fields))


def rows(table: pl.DataFrame) -> list[SimpleNamespace]:
    """The rows of a table, each with its values as attributes; if they have one, their place too."""
    found = [SimpleNamespace(**row) for row in table.rows(named=True)]
    for row in found:
        if hasattr(row, "court_x_m"):
            row.place = None if row.court_x_m is None else (row.court_x_m, row.court_y_m)
    return found
