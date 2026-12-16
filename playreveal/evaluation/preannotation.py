"""Turn SAM 3 video outputs into bench boxes (pre-annotation, always human-corrected).

Pure conversion; the model itself runs in playreveal/evaluation/sam_runner.py.
SAM keeps per-frame state that grows with the video, so long clips run in
overlapping chunks (one fresh session each) whose object ids are stitched on the
shared boundary frame.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import count
from typing import TypeVar

import numpy as np

from playreveal.evaluation.annotations import AnnotatedBox, TrackClass

T = TypeVar("T")


@dataclass(frozen=True)
class SamFrame:
    """Objects SAM tracks on one frame (0-based index, boxes in original pixels, XYXY)."""

    frame_idx: int
    object_ids: list[int]
    boxes_xyxy: list[tuple[float, float, float, float]]
    prompt_to_obj_ids: Mapping[str, list[int]]


def sam_frames_to_boxes(
    frames: Iterable[SamFrame], prompt_classes: Mapping[str, TrackClass]
) -> list[AnnotatedBox]:
    """Bench boxes (1-based frames) whose class is decided per object by vote.

    A person never changes role, so a different prompt on some frames is a SAM mistake: the
    object takes the class of the prompt that found it on most of its frames (a tie keeps the
    class seen first) and every one of its boxes carries it.
    """
    votes: dict[int, dict[TrackClass, int]] = {}  # insertion order = first seen first
    raw: list[tuple[int, int, tuple[float, float, float, float]]] = []
    for frame in frames:
        for prompt, obj_ids in frame.prompt_to_obj_ids.items():
            if prompt in prompt_classes:
                for obj_id in obj_ids:
                    tally = votes.setdefault(obj_id, {})
                    tally[prompt_classes[prompt]] = tally.get(prompt_classes[prompt], 0) + 1
        for obj_id, box in zip(frame.object_ids, frame.boxes_xyxy, strict=True):
            raw.append((frame.frame_idx, obj_id, box))
    obj_class = {obj: max(tally, key=tally.__getitem__) for obj, tally in votes.items()}
    boxes: list[AnnotatedBox] = []
    for frame_idx, obj_id, (x1, y1, x2, y2) in raw:
        cls = obj_class.get(obj_id)
        if cls is None or x2 <= x1 or y2 <= y1:
            continue
        boxes.append(AnnotatedBox(frame=frame_idx + 1, track_id=obj_id, x=x1, y=y1,
                                  w=x2 - x1, h=y2 - y1, cls=cls))
    return boxes


def drop_oversized(
    boxes: Iterable[AnnotatedBox], max_side_frac: Mapping[TrackClass, float], *, frame_height: int
) -> list[AnnotatedBox]:
    """Boxes whose longest side fits the cap of their class (a fraction of the frame height)."""
    return [b for b in boxes
            if b.cls not in max_side_frac or max(b.w, b.h) <= max_side_frac[b.cls] * frame_height]

def overlapping_chunks(items: Iterator[T], size: int) -> Iterator[tuple[int, list[T]]]:
    """(start index, items) chunks of *size* where each chunk starts on the previous one's last item."""
    if size < 2:
        raise ValueError(f"chunk size must be at least 2, got {size}")
    chunk: list[T] = []
    start = 0
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield start, chunk
            start += size - 1
            chunk = [chunk[-1]]
    if len(chunk) > 1 or (chunk and start == 0):
        yield start, chunk


def _prompt_of(frame: SamFrame) -> dict[int, str]:
    return {obj_id: prompt for prompt, ids in frame.prompt_to_obj_ids.items() for obj_id in ids}


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _match_boundary(
    prev: SamFrame, first: SamFrame, iou_threshold: float, person_prompts: frozenset[str] = frozenset()
) -> dict[int, int]:
    """Local id of *first* -> global id of *prev* for the same object (best IoU).

    The prompt must match, except among *person_prompts*: a person is one person whichever
    prompt SAM used on each session.
    """
    from scipy.optimize import linear_sum_assignment

    if not prev.object_ids or not first.object_ids:
        return {}
    prev_prompt, first_prompt = _prompt_of(prev), _prompt_of(first)
    iou = np.zeros((len(first.object_ids), len(prev.object_ids)))
    for i, (local, box) in enumerate(zip(first.object_ids, first.boxes_xyxy, strict=True)):
        for j, (glob, prev_box) in enumerate(zip(prev.object_ids, prev.boxes_xyxy, strict=True)):
            a, b = first_prompt.get(local), prev_prompt.get(glob)
            if a == b or (a in person_prompts and b in person_prompts):
                iou[i, j] = _iou(box, prev_box)
    iou[iou < iou_threshold] = 0.0  # sub-threshold pairs must not outweigh a valid one
    rows, cols = linear_sum_assignment(iou, maximize=True)
    return {first.object_ids[i]: prev.object_ids[j]
            for i, j in zip(rows, cols, strict=True) if iou[i, j] >= iou_threshold}


def _to_global(frame: SamFrame, start: int, mapping: dict[int, int], new_ids: Iterator[int]) -> SamFrame:
    for local in frame.object_ids:
        if local not in mapping:
            mapping[local] = next(new_ids)
    return SamFrame(
        frame_idx=start + frame.frame_idx,
        object_ids=[mapping[i] for i in frame.object_ids],
        boxes_xyxy=list(frame.boxes_xyxy),
        prompt_to_obj_ids={p: [mapping.setdefault(i, next(new_ids)) for i in ids]
                           for p, ids in frame.prompt_to_obj_ids.items()},
    )


def _subset(frame: SamFrame, keep: set[int]) -> SamFrame:
    """*frame* restricted to the object ids in *keep* (boxes and prompts follow)."""
    pairs = [(i, b) for i, b in zip(frame.object_ids, frame.boxes_xyxy, strict=True) if i in keep]
    return SamFrame(
        frame_idx=frame.frame_idx,
        object_ids=[i for i, _ in pairs],
        boxes_xyxy=[b for _, b in pairs],
        prompt_to_obj_ids={p: [i for i in ids if i in keep] for p, ids in frame.prompt_to_obj_ids.items()},
    )


def _claim_late(
    boundary: SamFrame, frame: SamFrame, mapping: dict[int, int], iou_threshold: float,
    person_prompts: frozenset[str],
) -> None:
    """Let the ids new on *frame* claim boundary objects nobody continues yet (in place)."""
    unclaimed = set(boundary.object_ids) - set(mapping.values())
    fresh = set(frame.object_ids) - set(mapping)
    if unclaimed and fresh:
        mapping.update(_match_boundary(_subset(boundary, unclaimed), _subset(frame, fresh), iou_threshold,
                                       person_prompts))


def stitch_chunks(
    chunks: Iterable[tuple[int, Iterable[SamFrame]]], *, iou_threshold: float, grace_frames: int = 0,
    person_prompts: frozenset[str] = frozenset(),
) -> Iterator[SamFrame]:
    """Frames of overlapping chunks (local indices and ids) as one video with global ids.

    The first frame of every chunk after the first repeats the previous chunk's last
    frame: it is only used to carry ids across and is not yielded again. A new session
    can take a few frames to re-detect an object of that frame: during the first
    *grace_frames* frames of a chunk a new local id may still claim a boundary object
    that no other id continues (same prompt, IoU with its boundary box). *person_prompts* are
    interchangeable when matching (see _match_boundary).
    """
    new_ids = count(1)
    last: SamFrame | None = None
    for start, frames in chunks:
        mapping: dict[int, int] = {}
        boundary = last
        for local_frame in frames:
            if last is not None and local_frame.frame_idx == 0:
                mapping = _match_boundary(last, local_frame, iou_threshold, person_prompts)
                continue
            if boundary is not None and local_frame.frame_idx <= grace_frames:
                _claim_late(boundary, local_frame, mapping, iou_threshold, person_prompts)
            last = _to_global(local_frame, start, mapping, new_ids)
            yield last
