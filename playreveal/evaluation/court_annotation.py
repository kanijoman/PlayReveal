"""Court annotation of the calibration bench, one frame at a time (#183).

Which frames of each clip to annotate (`bench/court-frames.json`), the court drawn from the points a
person placed (a point on another sport's line shows up before saving: the drawing misses the painted
lines and the point deviates from the others) and the save of one frame's points into the clip's
`keypoints.json`, the format the calibration bench already reads. Every frame stands alone: there is
no interpolation between frames and no automatic draft, so the reference comes from the person only.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from playreveal.config import CourtTrackingConfig, PreannotationConfig
from playreveal.court.auto_anchor import has_well_spread_quad
from playreveal.court.court_lines import line_polylines
from playreveal.court.landmarks import LANDMARKS_BY_ID
from playreveal.evaluation.annotations import (
    ClipAnnotation,
    load_annotation,
    read_json_parts,
    save_annotation,
)
from playreveal.evaluation.atomic import write_bytes_atomic
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.court_check import NodeCheck, check_nodes
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography, project

COURT_FRAMES_SUBDIR = "court-frames"  # <bench_dir>/court-frames/<clip>/<frame>.jpg
_DRAW_MARGIN = 1.5  # image sizes around the centre: farther strokes come from near-horizon projections
_JPEG_QUALITY = 95  # the painted lines must stay sharp to click on them
_SAVING = threading.Lock()  # a save reads the clip, changes one frame and writes it whole: one at a time

Points = Mapping[str, tuple[float, float]]
Status = Literal["ok", "too_few", "degenerate"]
# How far the points could be checked against each other (None when they draw no court):
# exact: 4 points, the court passes through all of them whatever they are; agree: every point within
# the threshold of the court drawn; deviating: some are named; unclear: they do not agree and are too
# few, or too close together, to tell which is wrong (#185).
Check = Literal["exact", "agree", "deviating", "unclear"]


@dataclass(frozen=True)
class CourtOverlay:
    status: Status  # ok: the points fix the court; too_few: under 4; degenerate: 3 on a line, ...
    lines: list[list[tuple[float, float]]] = field(default_factory=list)  # court markings, image pixels
    residuals: dict[str, float] = field(default_factory=dict)  # px from the court drawn
    deviating: list[str] = field(default_factory=list)  # points off where the others put them (not drawn from)
    check: Check | None = None
    unchecked: list[str] = field(default_factory=list)  # agreeing points the others place too loosely (#185)


def load_court_frames(path: Path, clips: Mapping[str, BenchClip]) -> dict[str, list[int]]:
    """Frames to annotate per clip (numbered from 1), sorted; no file means nothing to annotate.

    Raises ValueError naming the clip and frame that do not fit the manifest.
    """
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: se esperaba {{\"<clip>\": [fotogramas]}}")
    return {clip_id: _clip_frames(path.name, clip_id, listed, clips.get(clip_id)) for clip_id, listed in raw.items()}


def court_is_annotated_in_the_web(path: Path, clip_id: str) -> bool:
    """Whether the list of frames to annotate (`load_court_frames`) names the clip: then its court comes
    from the web only, never from CVAT (#184)."""
    return path.is_file() and clip_id in json.loads(path.read_text(encoding="utf-8"))


def _clip_frames(file_name: str, clip_id: str, listed: object, clip: BenchClip | None) -> list[int]:
    """The frames listed for one clip, sorted; ValueError naming what does not fit the manifest."""
    if clip is None:
        raise ValueError(f"{file_name}: el clip {clip_id} no está en el manifiesto")
    if not isinstance(listed, list) or not all(isinstance(f, int) for f in listed):
        raise ValueError(f"{file_name}: los fotogramas de {clip_id} no son una lista de enteros")
    wrong = sorted({f for f in listed if not 1 <= f <= clip.frames} | {f for f in listed if listed.count(f) > 1})
    if wrong:
        raise ValueError(f"{file_name}: {clip_id} tiene fotogramas fuera de 1..{clip.frames} o repetidos: {wrong}")
    return sorted(listed)


def court_frame_path(bench_dir: Path, clip_id: str, frame: int) -> Path:
    """Where the picture of *frame* (numbered from 1) of a clip is kept to annotate its court."""
    return bench_dir / COURT_FRAMES_SUBDIR / clip_id / f"{frame}.jpg"


def extract_court_frames(video: Path, frames: Iterable[int], bench_dir: Path, *, clip_id: str, fps: float,
                         on_frame: Callable[[], None] | None = None) -> list[int]:
    """Write the pictures of *frames* that are not on disk yet, read as the bench reads the clip (from 1,
    at its fps), and return the frames written. Reading stops after the last one; a frame past the end
    of the video is not written. Raises VideoReadError for a video that cannot be read."""
    import cv2  # noqa: PLC0415 (lazy)

    from playreveal.ingestion.video_reader import VideoReader  # noqa: PLC0415 (lazy: OpenCV)

    missing = sorted(f for f in set(frames) if not court_frame_path(bench_dir, clip_id, f).is_file())
    written: list[int] = []
    for number, frame in enumerate(VideoReader(video, target_fps=fps).frames() if missing else (), start=1):
        if number in missing:
            jpeg = cv2.imencode(".jpg", frame.bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])[1]
            # Not cv2.imwrite: it fails on non-ASCII paths on Windows.
            write_bytes_atomic(court_frame_path(bench_dir, clip_id, number), jpeg.tobytes())
            written.append(number)
            if on_frame is not None:
                on_frame()
        if number >= missing[-1]:
            break
    return written


def _court_of(points: Points) -> np.ndarray:
    unknown = sorted(set(points) - set(LANDMARKS_BY_ID))
    if unknown:
        raise ValueError(f"puntos de la pista desconocidos: {unknown}")
    endless = sorted(k for k, (u, v) in points.items() if not (math.isfinite(u) and math.isfinite(v)))
    if endless:  # 1e309 reads as infinity, which JSON cannot hold
        raise ValueError(f"puntos con coordenadas que no son finitas: {endless}")
    return np.array([[LANDMARKS_BY_ID[k].x_m, LANDMARKS_BY_ID[k].y_m] for k in points], dtype=np.float64)


def project_court_lines(court_to_image: np.ndarray, *, width: int, height: int,
                        step_m: float) -> list[list[tuple[float, float]]]:
    """Every court marking through the homography, as pixel polylines. Points behind the camera
    (depth <= 0) or far outside the image cut the stroke: it is never wrapped around."""
    lines: list[list[tuple[float, float]]] = []
    for _cls, court in line_polylines(step_m):
        q = np.c_[court, np.ones(len(court))] @ court_to_image.T
        front = q[:, 2] > 0
        px = q[:, :2] / np.where(front, q[:, 2], 1.0)[:, None]
        near = (np.abs(px[:, 0] - width / 2) < _DRAW_MARGIN * width) & (np.abs(px[:, 1] - height / 2) < _DRAW_MARGIN * height)
        keep = front & near
        runs = np.split(np.arange(len(court)), np.flatnonzero(np.diff(keep.astype(int))) + 1)
        lines += [[(round(float(x), 1), round(float(y), 1)) for x, y in px[run]]
                  for run in runs if len(run) >= 2 and keep[run[0]]]
    return lines


def _fit(points: Points, min_triangle_m2: float) -> tuple[Status, np.ndarray | None]:
    """The court -> image homography of the points, if they fix it: four of them with no three on a
    line of the court (clicking noise takes points of one line off it in the image, and a fit would
    then be found that is free along that line)."""
    court = _court_of(points)
    if len(points) < MIN_PLACED_POINTS:
        return "too_few", None
    if not has_well_spread_quad(court, min_triangle_m2):
        return "degenerate", None
    matrix = fit_homography(court, np.array(list(points.values()), dtype=np.float64))
    if matrix is None:
        return "degenerate", None
    centroid = np.append(court.mean(axis=0), 1.0)
    return "ok", (matrix if (matrix @ centroid)[2] > 0 else -matrix)  # the placed points are in front


def court_overlay(points: Points, *, width: int, height: int, step_m: float, deviation_px: float,
                  click_noise_px: float = PreannotationConfig().court_click_noise_px,
                  min_triangle_m2: float = CourtTrackingConfig().anchor_min_triangle_m2) -> CourtOverlay:
    """The court the points define, drawn over the image, and how far each point is from it.

    Points that deviate from the others are left out of the drawing: the court follows the points that
    agree, and the wrong one stands visibly off its line. Points that agree but that the others place
    too loosely to tell are named as unchecked (`court_check`, #185).
    """
    status, matrix = _fit(points, min_triangle_m2)
    if matrix is None:
        return CourtOverlay(status)
    nodes = check_nodes(points, threshold_px=deviation_px, click_noise_px=click_noise_px,
                        min_triangle_m2=min_triangle_m2)
    deviating = [name for name, _ in nodes.deviating]
    if deviating:
        _, agreeing = _fit({k: p for k, p in points.items() if k not in deviating}, min_triangle_m2)
        matrix = matrix if agreeing is None else agreeing
    pixels = project(matrix, _court_of(points))
    residuals = {k: round(float(np.hypot(*(pixels[i] - points[k]))), 1) for i, k in enumerate(points)}
    return CourtOverlay(status, project_court_lines(matrix, width=width, height=height, step_m=step_m),
                        residuals, deviating, _check(residuals, nodes, deviation_px), nodes.unchecked)


def _check(residuals: Mapping[str, float], nodes: NodeCheck, deviation_px: float) -> Check:
    if nodes.deviating:
        return "deviating"
    if len(residuals) == MIN_PLACED_POINTS:
        return "exact"
    if nodes.agreed is False:  # no four place the others: small residuals of the fit of all prove nothing
        return "unclear"
    return "agree" if max(residuals.values()) <= deviation_px else "unclear"


def frame_points(directory: Path, *, frame: int) -> dict[str, tuple[float, float]]:
    """The points saved for *frame* (none when the clip or the frame has no annotation)."""
    keypoints = read_json_parts(directory, ("keypoints",)).get("keypoints", {})
    saved = keypoints.get(str(frame), {}) if isinstance(keypoints, dict) else {}
    return {k: (float(u), float(v)) for k, (u, v) in saved.items()}


def save_court_frame(directory: Path, *, clip_id: str, n_frames: int, frame: int, points: Points) -> None:
    """Replace the points of *frame* in the clip's annotation (no points: the frame is removed).

    The rest of the clip (boxes, other frames, segments) is kept; a clip without annotation gets a
    complete one. Points that do not fix the court are saved too (a central view shows little more
    than the halfway line, and its points still measure a calibration): the page says they cannot be
    checked. Raises ValueError, before writing anything, for a frame outside the clip and for a point
    that is not a court landmark or has no finite place.
    """
    if not 1 <= frame <= n_frames:
        raise ValueError(f"el fotograma {frame} está fuera del clip (1..{n_frames})")
    _court_of(points)
    with _SAVING:
        annotation = (load_annotation(directory, clip_id=clip_id, n_frames=n_frames)
                      if (directory / "tracks.txt").is_file() else ClipAnnotation(clip_id=clip_id))
        keypoints = {f: dict(p) for f, p in annotation.keypoints.items() if f != frame}
        if points:
            keypoints[frame] = {k: (float(u), float(v)) for k, (u, v) in points.items()}
        save_annotation(annotation.model_copy(update={"keypoints": keypoints}), directory, manual=False)
