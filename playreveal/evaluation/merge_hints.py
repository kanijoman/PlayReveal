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
from playreveal.evaluation.consistency import role_from_attributes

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
    if not 0 < gap <= max_gap + 1:  # max_gap counts the missing frames
        return None
    dx = (nxt.first.x + nxt.first.w / 2) - (prev.last.x + prev.last.w / 2)
    dy = (nxt.first.y + nxt.first.h / 2) - (prev.last.y + prev.last.h / 2)
    allowed = prev.last.h * (max_shift_heights * gap + 0.5)  # half a body of slack for the boxes
    score = math.hypot(dx, dy) / allowed
    return score if score <= 1.0 else None


def _refill(a: TrackAttributes, b: TrackAttributes) -> str:
    parts = [f"{f}={getattr(a, f) or getattr(b, f)}" for f in _FIELDS if getattr(a, f) or getattr(b, f)]
    return " ".join(parts) if parts else "sin atributos que rellenar"


@dataclass(frozen=True)
class _Link:
    prev: _Span
    nxt: _Span
    score: float

    @property
    def wrong_class(self) -> bool:
        """Player and referee never turn into each other: one of the two labels is wrong."""
        return self.prev.cls != self.nxt.cls

    @property
    def gap(self) -> int:
        return self.nxt.first.frame - self.prev.last.frame


def _candidates(annotation: ClipAnnotation, spans: list[_Span], max_gap: int, max_shift: float) -> list[_Link]:
    empty = TrackAttributes()
    links = []
    for prev in spans:
        for nxt in spans:
            score = _score(prev, nxt, max_gap, max_shift)
            if prev is nxt or score is None:
                continue
            link = _Link(prev, nxt, score)
            attrs = (annotation.tracks.get(prev.track_id, empty), annotation.tracks.get(nxt.track_id, empty))
            if link.wrong_class or _compatible(*attrs):  # a wrong class makes the attributes unreliable
                links.append(link)
    return links


def _select(annotation: ClipAnnotation, spans: list[_Span], candidates: list[_Link]) -> list[_Link]:
    """Greedy one-to-one links: same class first, then nearest in time, then closest."""
    empty = TrackAttributes()
    chain_attrs = {sp.track_id: annotation.tracks.get(sp.track_id, empty) for sp in spans}
    chain_of = {sp.track_id: sp.track_id for sp in spans}  # track -> chain id (union of linked tracks)
    used_prev: set[int] = set()
    used_next: set[int] = set()
    chosen: list[_Link] = []
    for link in sorted(candidates, key=lambda c: (c.wrong_class, c.gap, c.score)):
        prev, nxt = link.prev.track_id, link.nxt.track_id
        if prev in used_prev or nxt in used_next:
            continue
        head, tail = chain_of[prev], chain_of[nxt]
        if not link.wrong_class:
            if head == tail or not _compatible(chain_attrs[head], chain_attrs[tail]):
                continue  # the whole chain must stay one person, not only each pair
            chain_attrs[head] = TrackAttributes(**{f: getattr(chain_attrs[head], f) or getattr(chain_attrs[tail], f)
                                                   for f in _FIELDS})
            for track, chain in chain_of.items():
                if chain == tail:
                    chain_of[track] = head
        used_prev.add(prev)
        used_next.add(nxt)
        chosen.append(link)
    return chosen


_ROLE = {TrackClass.PLAYER: "jugador", TrackClass.REFEREE: "árbitro"}


def _which_class(link: _Link, annotation: ClipAnnotation) -> str:
    """Which of the two classes the attributes (team/jersey: player; «Árbitro N»: referee) doubt."""
    empty = TrackAttributes()
    inferred = {sp.track_id: role_from_attributes(annotation.tracks.get(sp.track_id, empty))
                for sp in (link.prev, link.nxt)}
    suspects = [sp for sp in (link.prev, link.nxt) if inferred[sp.track_id] not in (None, sp.cls)]
    if len(suspects) == 1:
        sp = suspects[0]
        return (f"Por sus atributos el track {sp.track_id} es {_ROLE[inferred[sp.track_id]]}: "  # type: ignore[index]
                f"probablemente es su clase la errónea; corrígela antes de fusionar")
    if all(inferred[sp.track_id] == sp.cls for sp in (link.prev, link.nxt)):
        return "Los atributos confirman las dos clases: probablemente son personas distintas (falso aviso)"
    return "Corrígela antes de fusionar"


def _describe(link: _Link, annotation: ClipAnnotation) -> str:
    empty = TrackAttributes()
    prev, nxt = link.prev, link.nxt
    where = (f"track {nxt.track_id} (desde el fotograma CVAT {nxt.first.frame - 1}) parece continuar el "
             f"track {prev.track_id} (hasta el {prev.last.frame - 1}; hueco de {link.gap - 1})")
    if link.wrong_class:
        return (f"{where}, pero son de clase distinta ({prev.cls.name.lower()} y {nxt.cls.name.lower()}): "
                f"una clase está mal (un jugador no pasa a árbitro ni al revés). {_which_class(link, annotation)}")
    refill = _refill(annotation.tracks.get(prev.track_id, empty), annotation.tracks.get(nxt.track_id, empty))
    return f"{where}: fusionar en CVAT y rellenar {refill}"


def merge_suggestions(
    annotation: ClipAnnotation, *, max_gap_frames: int, max_shift_heights: float
) -> list[str]:
    """One line per track that looks like the continuation of another, ordered by frame.

    No overlap in time, a gap of at most *max_gap_frames*, a jump a runner could make
    (*max_shift_heights* body heights per frame) and no contradicting team/jersey/name.
    Each track continues at most one track and is continued by at most one; the nearest
    in time is preferred (a chain of fragments links one to the next), then the closest.
    A player and a referee never merge: such a pair is reported as a wrong class instead
    (player <-> other person, a substitution, is not a person track and is never reported).
    """
    spans = _spans(annotation)
    chosen = _select(annotation, spans, _candidates(annotation, spans, max_gap_frames, max_shift_heights))
    return [_describe(link, annotation) for link in sorted(chosen, key=lambda c: c.nxt.first.frame)]
