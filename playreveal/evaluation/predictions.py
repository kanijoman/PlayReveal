"""Predictions of a system under evaluation, one directory per clip.

Same conventions as the annotations (1-based source frames, MOT boxes), so any
candidate (current pipeline, A/B/C comparison) is scored by the same code:
  tracks.txt         MOT boxes; people may use any person class, balls class 3
  homographies.json  image→court 3×3 matrix per frame: {"<frame>": [[...], [...], [...]]}
  court.json         [27.3, 14.6]: length and width (m) of the court of those matrices; 28 x 15 without it
  teams.json         {"<track_id>": "A"}: the team of each player; which one is at home, nobody has to know
  events.json        [{"frame": f, "kind": "shot"}]
  run.json           {"wall_s": 12.3, "processed_fps": 9.8, "vram_peak_mb": 2100.0}
"""

from __future__ import annotations

import errno
import json
import math
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    AnnotatedEvent,
    check_boxes,
    mot_text,
    read_mot,
)
from playreveal.utils.atomic import write_files_atomic

_TRACKS_FILE = "tracks.txt"
_PARTS = ("homographies", "court", "teams", "events", "run")  # a JSON of each


class RunStats(BaseModel):
    model_config = {"frozen": True}

    wall_s: float = Field(ge=0.0)
    processed_fps: float = Field(ge=0.0)
    vram_peak_mb: float | None = Field(None, ge=0.0)


class ClipPrediction(BaseModel):
    clip_id: str
    boxes: list[AnnotatedBox] = []
    homographies: dict[int, list[list[float]]] = {}
    court: CourtSize = OFFICIAL_COURT
    teams: dict[int, str] = {}
    events: list[AnnotatedEvent] = []
    run: RunStats | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ClipPrediction:
        """What a converter with a bug would get wrong without anyone noticing (#130).

        One id on two people in a frame scored a perfect HOTA (TrackEval refuses it); a matrix that is
        not a finite 3x3 breaks the reprojection metric far from where the file was written.
        """
        check_boxes(self.boxes)
        for frame, matrix in self.homographies.items():
            if frame < 1:
                raise ValueError(f"homography of frame {frame}: frames count from 1")
            if len(matrix) != 3 or any(len(row) != 3 for row in matrix) or not all(
                    math.isfinite(v) for row in matrix for v in row):
                raise ValueError(f"homography of frame {frame} is not a finite 3x3 matrix")
        return self

    def max_frame(self) -> int:
        frames = [b.frame for b in self.boxes] + [e.frame for e in self.events] + list(self.homographies)
        return max(frames, default=0)

    def check_fits_clip(self, n_frames: int) -> None:
        """Raise ValueError when the prediction reaches past the clip it is for."""
        if self.max_frame() > n_frames:
            raise ValueError(f"{self.clip_id}: prediction reaches frame {self.max_frame()} "
                             f"but the clip has {n_frames} frames")


def save_prediction(prediction: ClipPrediction, directory: Path) -> None:
    data = prediction.model_dump(mode="json")
    files = {directory / _TRACKS_FILE: mot_text(prediction.boxes)}
    files |= {directory / f"{name}.json": json.dumps(data[name]) + "\n"
              for name in _PARTS if data[name] is not None}
    write_files_atomic(files)
    for name in _PARTS:  # the directory describes this prediction, not an older one
        if data[name] is None:
            (directory / f"{name}.json").unlink(missing_ok=True)


def load_prediction(directory: Path, *, clip_id: str, n_frames: int | None = None) -> ClipPrediction:
    """Load and validate a candidate's prediction; with *n_frames*, its frames must lie within the clip."""
    tracks_path = directory / _TRACKS_FILE
    if not tracks_path.is_file():
        raise FileNotFoundError(errno.ENOENT, "prediction not found", str(tracks_path))
    fields: dict[str, object] = {"clip_id": clip_id, "boxes": read_mot(tracks_path)}
    for name in _PARTS:
        path = directory / f"{name}.json"
        if path.is_file():
            fields[name] = json.loads(path.read_text(encoding="utf-8"))
    prediction = ClipPrediction.model_validate(fields)
    if n_frames is not None:
        prediction.check_fits_clip(n_frames)
    return prediction
