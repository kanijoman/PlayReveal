"""Ground-truth annotations of a bench clip (schema version 1).

One directory per clip (frames are 1-based source frames, as in MOT):
  tracks.txt      MOT: frame,track_id,x,y,w,h,1,class,visibility  (pixels, top-left + size)
  tracks.json     per-track attributes: {"<track_id>": {"team": "A", "jersey": "35", "name": "Marta"}}
  keypoints.json  court landmarks seen per frame: {"<frame>": {"<landmark_id>": [u, v]}}
  segments.json   shot intervals: [{"start": f, "end": f, "kind": "live"}]  (inclusive)
  events.json     game events: [{"frame": f, "kind": "shot"}]
  clock.json      arena scoreboard readings: [{"frame": f, "period": 1, "clock_s": 319.0,
                  "home": 5, "away": 6, "shot_clock_s": 18.0}]  (score and shot clock optional)
Only tracks.txt is required; a missing JSON file means "not annotated".
"""

from __future__ import annotations

import errno
import json
from collections.abc import Iterable
from enum import IntEnum, StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.atomic import write_files_atomic, write_text_atomic

_TRACKS_FILE = "tracks.txt"
CVAT_PARTS = ("tracks", "keypoints")  # JSON parts that come from CVAT (the boxes are tracks.txt)
MANUAL_PARTS = ("segments", "events", "clock")  # edited by hand, never in CVAT
_JSON_PARTS = (*CVAT_PARTS, *MANUAL_PARTS)
_STRICT = ConfigDict(frozen=True, extra="forbid")  # a mistyped key must fail, not vanish on a rewrite


class TrackClass(IntEnum):
    PLAYER = 1
    REFEREE = 2
    BALL = 3
    HOOP = 4
    OTHER_PERSON = 5  # bench, coaches, public: never scored as a miss or a false positive


class SegmentKind(StrEnum):
    LIVE = "live"  # main game camera
    REPLAY = "replay"
    TRANSITION = "transition"  # wipe or logo animation between live and replay
    OTHER = "other"  # close-ups, crowd, graphics


class AnnotatedBox(BaseModel):
    model_config = {"frozen": True}

    frame: int = Field(ge=1)
    track_id: int = Field(ge=0)
    x: float
    y: float
    w: float = Field(gt=0)
    h: float = Field(gt=0)
    cls: TrackClass
    visibility: float = Field(1.0, ge=0.0, le=1.0)


class TrackAttributes(BaseModel):
    """Who a person track is: `jersey` is the shirt number (matches a roster), `name` free text.

    `name` exists for players recognised without a visible number and for unofficial games
    (pre-season, training) that have no roster. A non-numeric `jersey` is a name typed in the
    wrong field (before `name` existed): it moves to `name` unless one is already set.
    """

    model_config = _STRICT

    team: str | None = None
    jersey: str | None = None
    name: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _split_name_from_jersey(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        fields = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in data.items()}
        jersey = fields.get("jersey")
        if isinstance(jersey, str) and not jersey.isdigit() and not fields.get("name"):
            fields["name"], fields["jersey"] = jersey, None
        return fields


class Segment(BaseModel):
    model_config = _STRICT

    start: int = Field(ge=1)
    end: int = Field(ge=1)
    kind: SegmentKind

    @model_validator(mode="after")
    def _ordered(self) -> Segment:
        if self.end < self.start:
            raise ValueError(f"segment end {self.end} before start {self.start}")
        return self


class AnnotatedEvent(BaseModel):
    model_config = _STRICT

    frame: int = Field(ge=1)
    kind: str = Field(min_length=1)


class ClockReading(BaseModel):
    """Game clock read from the arena scoreboard (remaining time in the period).

    Ground truth comes only from the physical scoreboard: the broadcast score
    graphic can lag behind or freeze, so it is a signal to evaluate, not a reference.
    """

    model_config = _STRICT

    frame: int = Field(ge=1)
    period: int = Field(ge=1)
    clock_s: float = Field(ge=0.0)
    home: int | None = Field(None, ge=0)
    away: int | None = Field(None, ge=0)
    shot_clock_s: float | None = Field(None, ge=0.0)


class ClipAnnotation(BaseModel):
    clip_id: str
    boxes: list[AnnotatedBox] = []
    tracks: dict[int, TrackAttributes] = {}
    keypoints: dict[int, dict[str, tuple[float, float]]] = {}
    segments: list[Segment] = []
    events: list[AnnotatedEvent] = []
    clock: list[ClockReading] = []

    @field_validator("boxes")
    @classmethod
    def _canonical_order(cls, boxes: list[AnnotatedBox]) -> list[AnnotatedBox]:
        return sorted(boxes, key=lambda b: (b.frame, b.track_id))

    @model_validator(mode="after")
    def _consistent(self) -> ClipAnnotation:
        check_boxes(self.boxes)
        missing = sorted(set(self.tracks) - {b.track_id for b in self.boxes})
        if missing:
            raise ValueError(f"tracks.json describes tracks without boxes: {missing}")
        unknown = sorted({lm for pts in self.keypoints.values() for lm in pts} - set(LANDMARKS_BY_ID))
        if unknown:
            raise ValueError(f"unknown court landmarks: {unknown}")
        ordered = sorted(self.segments, key=lambda s: s.start)
        for prev, nxt in zip(ordered, ordered[1:], strict=False):
            if nxt.start <= prev.end:
                raise ValueError(f"segments overlap at frame {nxt.start}")
        return self

    def max_frame(self) -> int:
        frames = [b.frame for b in self.boxes] + [e.frame for e in self.events]
        frames += [c.frame for c in self.clock]
        frames += list(self.keypoints) + [s.end for s in self.segments]
        return max(frames, default=0)

    def check_fits_clip(self, n_frames: int) -> None:
        """Raise ValueError when the annotation does not fit the clip it is stored for.

        Every frame must lie within the clip, and declared segments must cover all of it: a frame
        no segment marks would silently stop counting as live play (#129).
        """
        if self.max_frame() > n_frames:
            raise ValueError(
                f"{self.clip_id}: annotation reaches frame {self.max_frame()} "
                f"but the clip has {n_frames} frames"
            )
        gaps = self.unmarked_frames(n_frames)
        if gaps:
            raise ValueError(
                f"{self.clip_id}: segments.json does not cover frames {frame_ranges(gaps)} of 1..{n_frames}; "
                "mark every frame as live, replay, transition or other (without segments.json "
                "every frame counts as live)"
            )

    def unmarked_frames(self, n_frames: int) -> list[int]:
        """Frames of 1..n_frames that no segment covers; none when no segments are declared."""
        if not self.segments:
            return []
        marked = {f for seg in self.segments for f in range(seg.start, min(seg.end, n_frames) + 1)}
        return [f for f in range(1, n_frames + 1) if f not in marked]

    def segment_kind(self, frame: int) -> SegmentKind | None:
        for seg in self.segments:
            if seg.start <= frame <= seg.end:
                return seg.kind
        return None


def frame_ranges(frames: list[int]) -> str:
    """Sorted frames as inclusive ranges: «1-3, 7-10»."""
    runs: list[list[int]] = []
    for frame in frames:
        if runs and frame == runs[-1][1] + 1:
            runs[-1][1] = frame
        else:
            runs.append([frame, frame])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def check_boxes(boxes: list[AnnotatedBox]) -> None:
    """Raise ValueError unless each (frame, track) has one box and each track keeps one class (#130)."""
    classes: dict[int, TrackClass] = {}
    seen: set[tuple[int, int]] = set()
    for box in boxes:
        if (box.frame, box.track_id) in seen:
            raise ValueError(f"track {box.track_id} has two boxes in frame {box.frame} (one id on two people?)")
        seen.add((box.frame, box.track_id))
        if classes.setdefault(box.track_id, box.cls) != box.cls:
            raise ValueError(f"track {box.track_id} changes class at frame {box.frame}")


def mot_text(boxes: list[AnnotatedBox]) -> str:
    rows = sorted(boxes, key=lambda b: (b.frame, b.track_id))
    return "".join(
        f"{b.frame},{b.track_id},{b.x!r},{b.y!r},{b.w!r},{b.h!r},1,{int(b.cls)},{b.visibility!r}\n"
        for b in rows
    )


def write_mot(boxes: list[AnnotatedBox], path: Path) -> None:
    write_text_atomic(path, mot_text(boxes))


def read_mot(path: Path) -> list[AnnotatedBox]:
    boxes: list[AnnotatedBox] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f, tid, x, y, w, h, _conf, cls, vis = line.split(",")[:9]
        boxes.append(
            AnnotatedBox(
                frame=int(f), track_id=int(tid), x=float(x), y=float(y), w=float(w),
                h=float(h), cls=TrackClass(int(cls)), visibility=float(vis),
            )
        )
    return boxes


def json_text(value: object) -> str:
    return json.dumps(value, indent=1, ensure_ascii=False) + "\n"


def save_annotation(annotation: ClipAnnotation, directory: Path, *, manual: bool = True) -> None:
    """Write the annotation atomically (all files or none).

    `manual=False` leaves segments, events and clock as they are: import, download and link
    change only what comes from CVAT, and the parts a person edits by hand are never rewritten
    through the model.
    """
    data = annotation.model_dump(mode="json")
    files = {directory / _TRACKS_FILE: mot_text(annotation.boxes)}
    files |= {directory / f"{name}.json": json_text(data[name]) for name in (_JSON_PARTS if manual else CVAT_PARTS)}
    write_files_atomic(files)


def read_json_parts(directory: Path, names: Iterable[str] = _JSON_PARTS) -> dict[str, object]:
    """Raw content of the JSON parts of a clip that exist (a missing file means "not annotated")."""
    parts: dict[str, object] = {}
    for name in names:
        path = directory / f"{name}.json"
        if not path.is_file():
            continue
        try:
            parts[name] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            raise ValueError(f"{path.name} is not valid JSON: {err}") from err
    return parts


def load_segments(directory: Path, *, clip_id: str, n_frames: int) -> list[Segment]:
    """The clip's segments without needing its boxes; none declared means every frame is live play.

    Raises ValueError for segments that overlap, run past the clip or leave frames unmarked.
    """
    parts = read_json_parts(directory, ("segments",))
    if "segments" not in parts:
        return []
    annotation = ClipAnnotation.model_validate({"clip_id": clip_id, **parts})
    annotation.check_fits_clip(n_frames)
    return annotation.segments


def load_annotation(directory: Path, *, clip_id: str, n_frames: int) -> ClipAnnotation:
    """Load and validate a clip's annotation; frames must lie within 1..n_frames."""
    tracks_path = directory / _TRACKS_FILE
    if not tracks_path.is_file():
        raise FileNotFoundError(errno.ENOENT, "annotation not found", str(tracks_path))
    annotation = ClipAnnotation.model_validate(
        {"clip_id": clip_id, "boxes": read_mot(tracks_path), **read_json_parts(directory)}
    )
    annotation.check_fits_clip(n_frames)
    return annotation
