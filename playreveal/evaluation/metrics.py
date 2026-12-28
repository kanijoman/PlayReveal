"""Bench metrics: tracking (HOTA/IDF1/MOTA), ball, court reprojection and events.

Pure functions over annotation models. Tracking metrics are delegated to the
`trackers` evaluation module (TrackEval protocol): people (players and referees)
are the scored class, other people are distractors, balls and hoops are ignored.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from playreveal.court.landmarks import landmarks_of
from playreveal.court.models import OFFICIAL_COURT, CourtSize
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    AnnotatedEvent,
    ClipAnnotation,
    SegmentKind,
    TrackClass,
)

_PEOPLE = (TrackClass.PLAYER, TrackClass.REFEREE)
_MOT_SCORED_CLASS = 1  # MOT "pedestrian"
_MOT_DISTRACTOR_CLASS = 8  # MOT "distractor": matched predictions are not penalised


@dataclass(frozen=True)
class TrackingScores:
    hota: float
    deta: float
    assa: float
    idf1: float
    mota: float
    id_switches: int
    gt_detections: int


@dataclass(frozen=True)
class DetectionScores:
    recall: float
    precision: float | None  # None: no prediction at all, so nothing to be precise about
    gt_frames: int
    pred_frames: int


@dataclass(frozen=True)
class ReprojectionScores:
    mean_m: float | None
    p90_m: float | None
    frames_evaluated: int
    frames_annotated: int


@dataclass(frozen=True)
class EventScores:
    precision: float | None  # None: no prediction at all
    recall: float
    f1: float
    gt_events: int
    pred_events: int


def scored_frames(annotation: ClipAnnotation) -> set[int] | None:
    """Frames that count for perception metrics: live play only, when segments exist."""
    if not annotation.segments:
        return None
    return {
        f
        for seg in annotation.segments
        if seg.kind == SegmentKind.LIVE
        for f in range(seg.start, seg.end + 1)
    }


def _in_frames(boxes: list[AnnotatedBox], frames: set[int] | None) -> list[AnnotatedBox]:
    return boxes if frames is None else [b for b in boxes if b.frame in frames]


def _mot_line(box: AnnotatedBox, mot_class: int) -> str:
    return f"{box.frame},{box.track_id},{box.x},{box.y},{box.w},{box.h},1,{mot_class},1\n"


def tracking_scores(
    gt: list[AnnotatedBox],
    pred: list[AnnotatedBox],
    *,
    iou_threshold: float,
    frames: set[int] | None = None,
) -> TrackingScores | None:
    """HOTA, IDF1 and MOTA of the people tracks; None when the GT has no people."""
    gt_people = [b for b in _in_frames(gt, frames) if b.cls in _PEOPLE]
    if not gt_people:
        return None
    gt_others = [b for b in _in_frames(gt, frames) if b.cls == TrackClass.OTHER_PERSON]
    pred_people = [
        b for b in _in_frames(pred, frames) if b.cls not in (TrackClass.BALL, TrackClass.HOOP)
    ]
    if not pred_people:
        return TrackingScores(0.0, 0.0, 0.0, 0.0, 0.0, 0, len(gt_people))

    from trackers.eval import evaluate_mot_sequence

    with tempfile.TemporaryDirectory() as tmp:
        gt_path, pred_path = Path(tmp) / "gt.txt", Path(tmp) / "pred.txt"
        gt_path.write_text(
            "".join(_mot_line(b, _MOT_SCORED_CLASS) for b in gt_people)
            + "".join(_mot_line(b, _MOT_DISTRACTOR_CLASS) for b in gt_others),
            encoding="utf-8",
        )
        pred_path.write_text(
            "".join(_mot_line(b, _MOT_SCORED_CLASS) for b in pred_people), encoding="utf-8"
        )
        result = evaluate_mot_sequence(
            gt_path, pred_path, metrics=["CLEAR", "HOTA", "Identity"], threshold=iou_threshold
        )
    assert result.HOTA and result.CLEAR and result.Identity  # requested above
    return TrackingScores(
        hota=result.HOTA.HOTA,
        deta=result.HOTA.DetA,
        assa=result.HOTA.AssA,
        idf1=result.Identity.IDF1,
        mota=result.CLEAR.MOTA,
        id_switches=result.CLEAR.IDSW,
        gt_detections=len(gt_people),
    )


def _centre(box: AnnotatedBox) -> tuple[float, float]:
    return box.x + box.w / 2, box.y + box.h / 2


def _ball_matches(truth: AnnotatedBox, pred: AnnotatedBox, match_factor: float) -> bool:
    return math.dist(_centre(truth), _centre(pred)) <= match_factor * max(truth.w, truth.h)


def ball_scores(
    gt: list[AnnotatedBox],
    pred: list[AnnotatedBox],
    *,
    match_factor: float,
    frames: set[int] | None = None,
) -> DetectionScores | None:
    """Per-frame ball recall/precision. A prediction matches when its centre lies
    within match_factor × the GT ball size (zoom-independent). A frame with several GT balls
    (the game ball and a cart ball) counts as found when any of them is matched."""
    gt_balls: dict[int, list[AnnotatedBox]] = {}
    for b in _in_frames(gt, frames):
        if b.cls == TrackClass.BALL:
            gt_balls.setdefault(b.frame, []).append(b)
    if not gt_balls:
        return None
    pred_balls: dict[int, list[AnnotatedBox]] = {}
    for b in _in_frames(pred, frames):
        if b.cls == TrackClass.BALL:
            pred_balls.setdefault(b.frame, []).append(b)
    hits = 0
    for frame, truths in gt_balls.items():
        if any(_ball_matches(t, p, match_factor) for t in truths for p in pred_balls.get(frame, [])):
            hits += 1
    return DetectionScores(
        recall=hits / len(gt_balls),
        precision=hits / len(pred_balls) if pred_balls else None,
        gt_frames=len(gt_balls),
        pred_frames=len(pred_balls),
    )


def reprojection_scores(
    keypoints: Mapping[int, Mapping[str, tuple[float, float]]],
    homographies: Mapping[int, np.ndarray],
    court: CourtSize = OFFICIAL_COURT,
) -> ReprojectionScores | None:
    """Distance in metres between each annotated landmark projected with the
    predicted image→court homography and its true position in a *court* of that size."""
    places = {mark.id: (mark.x_m, mark.y_m) for mark in landmarks_of(court)}
    if not keypoints:
        return None
    errors: list[float] = []
    evaluated = 0
    for frame, points in keypoints.items():
        matrix = homographies.get(frame)
        if matrix is None or not points:
            continue
        evaluated += 1
        pixels = np.array([[u, v, 1.0] for u, v in points.values()]).T
        projected = np.asarray(matrix, dtype=float) @ pixels
        found = (projected[:2] / projected[2]).T
        for (x_m, y_m), lid in zip(found, points, strict=True):
            errors.append(math.dist((x_m, y_m), places[lid]))
    return ReprojectionScores(
        mean_m=float(np.mean(errors)) if errors else None,
        p90_m=float(np.percentile(errors, 90)) if errors else None,
        frames_evaluated=evaluated,
        frames_annotated=len(keypoints),
    )


def event_scores(
    gt: list[AnnotatedEvent],
    pred: list[AnnotatedEvent],
    *,
    tolerance_frames: int,
    frames: set[int] | None = None,
) -> EventScores | None:
    """Greedy one-to-one matching of same-kind events, closest pairs first.

    With *frames* only the events in those frames count, on both sides: the repeat of a shot is
    neither expected nor a false positive.
    """
    if frames is not None:
        gt = [e for e in gt if e.frame in frames]
        pred = [e for e in pred if e.frame in frames]
    if not gt:
        return None
    pairs = sorted(
        (abs(g.frame - p.frame), gi, pi)
        for gi, g in enumerate(gt)
        for pi, p in enumerate(pred)
        if g.kind == p.kind and abs(g.frame - p.frame) <= tolerance_frames
    )
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for _, gi, pi in pairs:
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
    tp = len(used_gt)
    precision = tp / len(pred) if pred else None
    recall = tp / len(gt)
    f1 = 2 * precision * recall / (precision + recall) if tp and precision else 0.0
    return EventScores(precision, recall, f1, len(gt), len(pred))
