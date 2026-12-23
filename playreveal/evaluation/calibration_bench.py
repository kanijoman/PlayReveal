"""Per-frame court calibration on the bench: the propagation baseline of #20.

The bench annotates court landmarks on some frames. Those are the ground truth of the reprojection
metric, and also what a person would click to calibrate: a frame with four or more landmarks is an
*anchor* (its homography is fitted from them, the way the manual flow does), and the court is carried
from it to the rest of its shot by `playreveal.court.propagation`. Anchors are not predicted (their
error would be the fit residual, not the method's): the frames that remain are scored as usual.

Frames are numbered from 1 as in the annotations; ``grays[k - 1]`` is frame *k*, analysed at
`CourtTrackingConfig.analysis_width` (``scale`` is that width over the real one).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from playreveal.config import AutoAnchorConfig, CourtLineFitConfig, CourtTrackingConfig
from playreveal.court.auto_anchor import (
    Shot,
    calibrate_shot,
    has_well_spread_quad,
    plan_shots,
    register_shot,
)
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID
from playreveal.court.line_fit import LineMaps
from playreveal.court.overlay import static_overlay_mask
from playreveal.court.propagation import is_shot_cut, propagate
from playreveal.evaluation.bench import BenchClip
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS, fit_homography
from playreveal.evaluation.metrics import reprojection_scores
from playreveal.ingestion.video_reader import VideoReader

Keypoints = Mapping[int, Mapping[str, tuple[float, float]]]


@dataclass(frozen=True)
class ClipCalibration:
    homographies: dict[int, np.ndarray]  # frame -> image -> court, in the pixels of the real video
    anchors: tuple[int, ...]  # frames calibrated by hand (the manual points the method needs)
    cuts: tuple[int, ...]  # first frame of every shot after the first
    uncovered: tuple[int, ...]  # annotated frames with neither an anchor nor a trusted chain


def grey_frames(
    path: Path, clip: BenchClip, cfg: CourtTrackingConfig, progress_cb: Callable[[int], None] | None = None
) -> tuple[list[np.ndarray], float]:
    """Every frame of the clip as grey at the analysis width, and that width over the real one.

    *progress_cb* receives the number of frames read so far.
    """
    import cv2

    scale = min(1.0, cfg.analysis_width / clip.width)
    size = (round(clip.width * scale), round(clip.height * scale))
    grays = []
    for frame in VideoReader(path, target_fps=clip.fps).frames():
        grey = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        grays.append(grey if scale == 1.0 else cv2.resize(grey, size, interpolation=cv2.INTER_AREA))
        if progress_cb is not None:
            progress_cb(len(grays))
    return grays, scale


def anchor_matrix(
    points: Mapping[str, tuple[float, float]], cfg: CourtTrackingConfig
) -> np.ndarray | None:
    """Image -> court homography fitted to annotated landmarks; None when they do not pin one down.

    Four points are not enough if three of them are collinear on the court (the key corners and the
    corner three of one baseline): the fit still returns a matrix, free along that line.
    """
    ids = list(points)
    court = np.array([[LANDMARKS_BY_ID[i].x_m, LANDMARKS_BY_ID[i].y_m] for i in ids], dtype=np.float64)
    pixels = np.array([points[i] for i in ids], dtype=np.float64).reshape(-1, 2)
    if len(court) < MIN_PLACED_POINTS or not has_well_spread_quad(court, cfg.anchor_min_triangle_m2):
        return None
    to_pixels = fit_homography(court, pixels)
    if to_pixels is None:
        return None
    matrix: np.ndarray = np.linalg.inv(to_pixels)
    return np.asarray(matrix / matrix[2, 2], dtype=np.float64)


def find_cuts(grays: Sequence[np.ndarray], cfg: CourtTrackingConfig) -> list[int]:
    """First frame (numbered from 1) of every shot after the first."""
    return [i + 1 for i in range(1, len(grays)) if is_shot_cut(grays[i - 1], grays[i], cfg)]


def _scaled(points: Mapping[str, tuple[float, float]], scale: float) -> dict[str, tuple[float, float]]:
    return {lid: (u * scale, v * scale) for lid, (u, v) in points.items()}


def _walks(pick: int, start: int, end: int, grays: Sequence[np.ndarray]) -> list[list[tuple[int, np.ndarray]]]:
    """Frames to walk from *pick* forward to the end of its shot and back to its start."""
    return [
        [(f, grays[f - 1]) for f in range(pick, end + 1)],
        [(f, grays[f - 1]) for f in range(pick, start - 1, -1)],
    ]


def _walk_from(
    grays: Sequence[np.ndarray],
    matrix: np.ndarray,
    pick: int,
    shot: tuple[int, int],
    cfg: CourtTrackingConfig,
    reached: dict[int, tuple[int, np.ndarray]],
    overlay: np.ndarray | None,
) -> None:
    """Carry *matrix* (the court at frame *pick*) over its shot; keep, per frame, the nearest anchor's."""
    for walk in _walks(pick, shot[0], shot[1], grays):
        for frame, carried in propagate(matrix, walk, cfg, overlay).items():
            if frame not in reached or abs(frame - pick) < reached[frame][0]:
                reached[frame] = (abs(frame - pick), carried)


def _cover_shot(
    grays: Sequence[np.ndarray],
    anchorable: Mapping[int, np.ndarray],
    sizes: Mapping[int, int],
    shot: tuple[int, int],
    cfg: CourtTrackingConfig,
    overlay: np.ndarray | None,
) -> tuple[list[int], dict[int, tuple[int, np.ndarray]]]:
    """Anchors needed in a shot and, per frame reached, (distance to its anchor, homography)."""
    start, end = shot
    here = {f: m for f, m in anchorable.items() if start <= f <= end}
    anchors: list[int] = []
    reached: dict[int, tuple[int, np.ndarray]] = {}
    while remaining := [f for f in here if f not in reached]:
        pick = max(remaining, key=lambda f: (sizes[f], -f))  # most landmarks; the earliest on a tie
        anchors.append(pick)
        _walk_from(grays, here[pick], pick, shot, cfg, reached, overlay)
    return anchors, reached


def predict_clip(
    grays: Sequence[np.ndarray], keypoints: Keypoints, *, scale: float, cfg: CourtTrackingConfig
) -> ClipCalibration:
    """Calibrate every frame the annotated anchors can reach; the others stay without a homography."""
    anchorable: dict[int, np.ndarray] = {}
    for frame, points in keypoints.items():
        matrix = anchor_matrix(_scaled(points, scale), cfg) if 1 <= frame <= len(grays) else None
        if matrix is not None:
            anchorable[frame] = matrix
    cuts = find_cuts(grays, cfg)
    edges = [1, *cuts, len(grays) + 1]
    overlay = static_overlay_mask(grays, cfg)
    anchors: list[int] = []
    reached: dict[int, np.ndarray] = {}
    sizes = {f: len(keypoints[f]) for f in anchorable}
    for start, stop in zip(edges, edges[1:], strict=False):
        shot_anchors, shot_reached = _cover_shot(grays, anchorable, sizes, (start, stop - 1), cfg, overlay)
        anchors += shot_anchors
        reached |= {f: m for f, (_, m) in shot_reached.items()}
    to_pixels = np.diag([scale, scale, 1.0])
    homographies = {f: m @ to_pixels for f, m in reached.items() if f not in anchors}
    uncovered = tuple(sorted(f for f in keypoints if f not in homographies and f not in anchors))
    return ClipCalibration(homographies, tuple(sorted(anchors)), tuple(cuts), uncovered)


def auto_shots(grays: Sequence[np.ndarray], track: CourtTrackingConfig) -> list[Shot]:
    """The shots of the clip, split at the cuts, each referenced on its middle frame."""
    return plan_shots(len(grays), find_cuts(grays, track))


def predict_clip_auto(
    grays: Sequence[np.ndarray],
    shots: Sequence[Shot],
    keypoints: Keypoints,
    maps: Mapping[int, LineMaps],
    annotated: Keypoints,
    *,
    scale: float,
    track: CourtTrackingConfig,
    auto: AutoAnchorConfig,
    fit: CourtLineFitConfig,
) -> ClipCalibration:
    """Calibrate every shot without manual points (#175): no frame is an anchor, all of them are scored.

    *keypoints* are the court keypoint model's landmarks of the sampled frames and *maps* the line maps
    of each shot's reference frame (real pixels, the maps carry their own scale); *annotated* only says
    which frames the bench scores, to report those left without a homography.
    """
    overlay = static_overlay_mask(grays, track)
    to_analysis = np.diag([scale, scale, 1.0])
    homographies: dict[int, np.ndarray] = {}
    for shot in shots:
        if shot.reference not in maps:
            continue
        registrations = register_shot(grays, shot, track, overlay)
        shot_points = {f: p for f, p in keypoints.items() if shot.start <= f <= shot.end}
        calibration = calibrate_shot(shot, registrations, shot_points, maps[shot.reference], scale, overlay,
                                     auto, fit, track)
        if calibration is not None:
            homographies |= {f: m @ to_analysis for f, m in calibration.homographies.items()}
    uncovered = tuple(sorted(f for f in annotated if f not in homographies))
    return ClipCalibration(homographies, (), tuple(s.start for s in shots[1:]), uncovered)


@dataclass(frozen=True)
class FrameError:
    frame: int
    landmarks: int  # annotated landmarks the error is measured on
    anchor_distance: int | None  # frames to the nearest anchor (how far the chain had to carry the court)
    error_m: float | None  # mean distance (m) over the landmarks; None when the frame has no homography


def frame_errors(keypoints: Keypoints, result: ClipCalibration) -> list[FrameError]:
    """The reprojection error of every annotated frame that is not an anchor, to see drift with distance."""
    rows = []
    for frame in sorted(f for f in keypoints if f not in result.anchors):
        matrix = result.homographies.get(frame)
        scores = reprojection_scores({frame: keypoints[frame]}, {frame: matrix}) if matrix is not None else None
        distance = min((abs(frame - a) for a in result.anchors), default=None)
        rows.append(FrameError(frame, len(keypoints[frame]), distance, scores.mean_m if scores else None))
    return rows


def _shot_of(frame: int, edges: Sequence[int]) -> tuple[int, int]:
    """First and last frame of the shot that contains *frame* (*edges*: first frames plus the end + 1)."""
    index = max(i for i, edge in enumerate(edges[:-1]) if edge <= frame)
    return edges[index], edges[index + 1] - 1


def draft_keypoints(
    grays: Sequence[np.ndarray],
    anchors: Mapping[int, Mapping[str, tuple[float, float]]],
    frames: Sequence[int],
    *,
    scale: float,
    frame_size: tuple[int, int],
    cfg: CourtTrackingConfig,
) -> dict[int, dict[str, tuple[float, float]]]:
    """Every court landmark inside the image at *frames*, carried from the anchors of their shots.

    The draft a person corrects (CVAT): *anchors* are landmarks measured by hand at a frame (pixels of
    the real video), enough to pin the court down. A frame the chain from its shot's anchors does not
    reach is left out: a wrong skeleton would be corrected into a wrong place. *frame_size* is the
    (width, height) of the real video: the limits of the image, which the analysis size cannot give
    back exactly.
    """
    edges = [1, *find_cuts(grays, cfg), len(grays) + 1]
    overlay = static_overlay_mask(grays, cfg)
    reached: dict[int, tuple[int, np.ndarray]] = {}
    for frame, points in anchors.items():
        matrix = anchor_matrix(_scaled(points, scale), cfg) if 1 <= frame <= len(grays) else None
        if matrix is None:
            raise ValueError(f"anchor frame {frame}: the landmarks do not pin down the court "
                             f"(four or more, none three on a line, on a frame of the clip)")
        _walk_from(grays, matrix, frame, _shot_of(frame, edges), cfg, reached, overlay)
    to_pixels = np.diag([scale, scale, 1.0])
    return {frame: visible_landmarks(reached[frame][1] @ to_pixels, frame_size) for frame in frames if frame in reached}


def visible_landmarks(image_to_court: np.ndarray, frame_size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """The court landmarks inside the image (*frame_size* = width, height), in its pixels."""
    width, height = frame_size
    inverse = np.linalg.inv(image_to_court)
    pixels = {lm.id: inverse @ np.array([lm.x_m, lm.y_m, 1.0]) for lm in COURT_LANDMARKS}
    inside = {k: (float(p[0] / p[2]), float(p[1] / p[2])) for k, p in pixels.items() if p[2] != 0}
    return {k: (u, v) for k, (u, v) in inside.items() if 0 <= u < width and 0 <= v < height}


def load_anchors(path: Path) -> dict[int, dict[str, tuple[float, float]]]:
    """Landmarks measured by hand: ``{"<frame>": {"<landmark id>": [u, v]}}`` in real-video pixels."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_repeated_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object keyed by frame number")
    anchors: dict[int, dict[str, tuple[float, float]]] = {}
    for key, points in data.items():
        if not key.isdigit() or str(int(key)) != key or int(key) < 1 or not isinstance(points, dict):
            raise ValueError(f"{path}: frame {key!r} must be a number from 1 with a landmark object")
        anchors[int(key)] = {lid: _pixel(path, key, lid, uv) for lid, uv in points.items()}
    return anchors


def _no_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"{', '.join(map(repr, repeated))} appears twice: the last would silently win")
    return dict(pairs)


def _pixel(path: Path, frame: str, landmark: str, uv: object) -> tuple[float, float]:
    ok = (isinstance(uv, list) and len(uv) == 2
          and all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in uv))
    if landmark not in LANDMARKS_BY_ID or not ok:
        raise ValueError(f"{path}: frame {frame}, {landmark!r}: a known landmark id and a finite [u, v] are expected")
    return float(uv[0]), float(uv[1])  # type: ignore[index]
