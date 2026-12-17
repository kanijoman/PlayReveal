"""Predictions of a system under evaluation, one directory per clip.

Same conventions as the annotations (1-based source frames, MOT boxes), so any
candidate (current pipeline, A/B/C comparison) is scored by the same code:
  tracks.txt         MOT boxes; people may use any person class, balls class 3
  homographies.json  image→court 3×3 matrix per frame: {"<frame>": [[...], [...], [...]]}
  events.json        [{"frame": f, "kind": "shot"}]
  run.json           {"wall_s": 12.3, "processed_fps": 9.8, "vram_peak_mb": 2100.0}
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from playreveal.evaluation.annotations import AnnotatedBox, AnnotatedEvent, mot_text, read_mot
from playreveal.evaluation.atomic import write_files_atomic

_TRACKS_FILE = "tracks.txt"


class RunStats(BaseModel):
    model_config = {"frozen": True}

    wall_s: float = Field(ge=0.0)
    processed_fps: float = Field(ge=0.0)
    vram_peak_mb: float | None = Field(None, ge=0.0)


class ClipPrediction(BaseModel):
    clip_id: str
    boxes: list[AnnotatedBox] = []
    homographies: dict[int, list[list[float]]] = {}
    events: list[AnnotatedEvent] = []
    run: RunStats | None = None


def save_prediction(prediction: ClipPrediction, directory: Path) -> None:
    data = prediction.model_dump(mode="json")
    files = {directory / _TRACKS_FILE: mot_text(prediction.boxes)}
    files |= {directory / f"{name}.json": json.dumps(data[name]) + "\n"
              for name in ("homographies", "events", "run") if data[name] is not None}
    write_files_atomic(files)


def load_prediction(directory: Path, *, clip_id: str) -> ClipPrediction:
    tracks_path = directory / _TRACKS_FILE
    if not tracks_path.is_file():
        raise FileNotFoundError(f"prediction not found: {tracks_path}")
    fields: dict[str, object] = {"clip_id": clip_id, "boxes": read_mot(tracks_path)}
    for name in ("homographies", "events", "run"):
        path = directory / f"{name}.json"
        if path.is_file():
            fields[name] = json.loads(path.read_text(encoding="utf-8"))
    return ClipPrediction.model_validate(fields)
