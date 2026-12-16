"""Suggest which cut person tracks are one person (read-only; the merge stays manual in CVAT, #83).

A person who leaves the shot and comes back, or whom the tracker loses, ends up as several
tracks. Merging them in CVAT (key M) creates a new track that inherits no attributes, so each
suggestion also lists what to fill in again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)

_PERSON = (TrackClass.PLAYER, TrackClass.REFEREE)
_FIELDS = ("team", "jersey", "name")


@dataclass(frozen=True)
class _Span:
    track_id: int
    cls: TrackClass
    first: AnnotatedBox
    last: AnnotatedBox


def _spans(annotation: ClipAnnotation) -> list[_Span]:
    by_track: dict[int, list[AnnotatedBox]] = {}
    for box in annotation.boxes:
        if box.cls in _PERSON:
            by_track.setdefault(box.track_id, []).append(box)
    return [_Span(t, boxes[0].cls, min(boxes, key=lambda b: b.frame), max(boxes, key=lambda b: b.frame))
            for t, boxes in by_track.items()]


def _compatible(a: TrackAttributes, b: TrackAttributes) -> bool:
    return all(getattr(a, f) is None or getattr(b, f) is None or getattr(a, f) == getattr(b, f)
               for f in _FIELDS)


def _score(prev: _Span, nxt: _Span, max_gap: int, max_shift_heights: float) -> float | None:
    """Distance of the jump over what a runner covers in the gap (≤ 1 = plausible), or None."""
    gap = nxt.first.frame - prev.last.frame
    if prev.cls != nxt.cls or not 0 < gap <= max_gap + 1:  # max_gap counts the missing frames
        return None
    dx = (nxt.first.x + nxt.first.w / 2) - (prev.last.x + prev.last.w / 2)
    dy = (nxt.first.y + nxt.first.h / 2) - (prev.last.y + prev.last.h / 2)
    allowed = prev.last.h * (max_shift_heights * gap + 0.5)  # half a body of slack for the boxes
    score = math.hypot(dx, dy) / allowed
    return score if score <= 1.0 else None


def _refill(a: TrackAttributes, b: TrackAttributes) -> str:
    parts = [f"{f}={getattr(a, f) or getattr(b, f)}" for f in _FIELDS if getattr(a, f) or getattr(b, f)]
    return " ".join(parts) if parts else "sin atributos que rellenar"


def merge_suggestions(
    annotation: ClipAnnotation, *, max_gap_frames: int, max_shift_heights: float
) -> list[str]:
    """One line per track that looks like the continuation of another, ordered by frame.

    Same class, no overlap in time, a gap of at most *max_gap_frames*, a jump a runner could
    make (*max_shift_heights* body heights per frame) and no contradicting team/jersey/name.
    Each track continues at most one track and is continued by at most one; the nearest
    in time is preferred (a chain of fragments links one to the next), then the closest.
    """
    spans = _spans(annotation)
    empty = TrackAttributes()
    pairs: list[tuple[float, _Span, _Span]] = []
    for prev in spans:
        for nxt in spans:
            attrs = (annotation.tracks.get(prev.track_id, empty), annotation.tracks.get(nxt.track_id, empty))
            score = _score(prev, nxt, max_gap_frames, max_shift_heights)
            if prev is not nxt and score is not None and _compatible(*attrs):
                pairs.append((score, prev, nxt))
    chain_attrs = {sp.track_id: annotation.tracks.get(sp.track_id, empty) for sp in spans}
    chain_of = {sp.track_id: sp.track_id for sp in spans}  # track -> chain id (union of linked tracks)
    used_prev: set[int] = set()
    used_next: set[int] = set()
    chosen: list[tuple[_Span, _Span]] = []
    for _, prev, nxt in sorted(pairs, key=lambda p: (p[2].first.frame - p[1].last.frame, p[0])):
        if prev.track_id in used_prev or nxt.track_id in used_next:
            continue
        head, tail = chain_of[prev.track_id], chain_of[nxt.track_id]
        if head == tail or not _compatible(chain_attrs[head], chain_attrs[tail]):
            continue  # the whole chain must stay one person, not only each pair
        used_prev.add(prev.track_id)
        used_next.add(nxt.track_id)
        chain_attrs[head] = TrackAttributes(**{f: getattr(chain_attrs[head], f) or getattr(chain_attrs[tail], f)
                                            for f in _FIELDS})
        for track, chain in chain_of.items():
            if chain == tail:
                chain_of[track] = head
        chosen.append((prev, nxt))
    lines = []
    for prev, nxt in sorted(chosen, key=lambda p: p[1].first.frame):
        a = annotation.tracks.get(prev.track_id, empty)
        b = annotation.tracks.get(nxt.track_id, empty)
        lines.append(
            f"track {nxt.track_id} (desde el fotograma CVAT {nxt.first.frame - 1}) parece continuar el "
            f"track {prev.track_id} (hasta el {prev.last.frame - 1}; hueco de "
            f"{nxt.first.frame - prev.last.frame - 1}): fusionar en CVAT y rellenar {_refill(a, b)}"
        )
    return lines
