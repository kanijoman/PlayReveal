"""Identity links: tracks of the same person that CVAT holds apart (#91, #125).

After a replay or a cut the same person comes back as a new track, and merging in CVAT drops the
attributes. A link group `[keep, other, ...]` is stored in the bench (links.json) and applied to
each imported annotation: the boxes of the other tracks move to `keep`, whose attributes win and
are completed from the others. A link that cannot hold (overlapping frames, different class,
contradicting attribute, a track that is not there) is skipped with a warning, never silently forced.

CVAT's export numbers the tracks by position (0..N-1) and renumbers them on every export, so
deleting or merging a track shifts the ids after it. Each linked track therefore also stores the
signature of its first box (class, frame, box): an import finds the track by it wherever its id
moved to, and a track whose signature is nowhere (its first box was edited, or it was deleted) is
reported instead of joining whatever now has its old id. Links written before signatures existed
(a bare list of groups) and links declared before the first import have none and go by id.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    TrackAttributes,
    TrackClass,
)

Signature = tuple[int, int, float, float, float, float]  # class, frame, x, y, w, h of a track's first box
_ATTRIBUTES = ("team", "jersey", "name")
_SIGNATURE_DECIMALS = 2


@dataclass(frozen=True)
class Links:
    """Groups of track ids that are one person (the first of each is kept) and how to recognise them."""

    groups: tuple[tuple[int, ...], ...] = ()
    signatures: Mapping[int, Signature] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        return {"groups": [list(g) for g in self.groups],
                "signatures": {str(i): list(sig) for i, sig in sorted(self.signatures.items())}}

    def to_text(self) -> str:
        """links.json as text: the groups on one line and one signature per line, easy to read."""
        rows = [f"  {json.dumps(str(i))}: {json.dumps(list(sig))}" for i, sig in sorted(self.signatures.items())]
        signatures = "{\n" + ",\n".join(rows) + "\n }" if rows else "{}"
        return f'{{\n "groups": {json.dumps([list(g) for g in self.groups])},\n "signatures": {signatures}\n}}\n'


def parse_links(raw: object) -> Links:
    """Validate the content of links.json: `{"groups": [...], "signatures": {...}}` or the older bare list."""
    if not isinstance(raw, dict):
        return Links(_parse_groups(raw))
    unknown = sorted(set(raw) - {"groups", "signatures"})
    if unknown:
        raise ValueError(f"links.json has unknown keys {unknown}")
    groups = _parse_groups(raw.get("groups", []))
    return Links(groups, _parse_signatures(raw.get("signatures", {}), {i for group in groups for i in group}))


def _parse_groups(raw: object) -> tuple[tuple[int, ...], ...]:
    """Groups of at least two distinct track ids, no id in two groups."""
    if not isinstance(raw, list):
        raise ValueError("links.json must be a list of groups of track ids")
    seen: set[int] = set()
    groups: list[tuple[int, ...]] = []
    for group in raw:
        ids = group if isinstance(group, list) else None
        if ids is None or len(ids) < 2 or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise ValueError(f"link group {group!r} needs at least two integer track ids")
        if len(set(ids)) != len(ids) or seen & set(ids):
            raise ValueError(f"link group {group!r} repeats a track id")
        seen.update(ids)
        groups.append(tuple(ids))
    return tuple(groups)


def _parse_signatures(raw: object, linked: set[int]) -> dict[int, Signature]:
    if not isinstance(raw, dict):
        raise ValueError("links.json signatures must be an object {track id: [class, frame, x, y, w, h]}")
    signatures: dict[int, Signature] = {}
    for key, value in raw.items():
        try:
            track_id = int(key)
        except ValueError as err:
            raise ValueError(f"links.json signature key {key!r} is not a track id") from err
        if track_id not in linked:
            raise ValueError(f"links.json has a signature for track {track_id}, which is in no link group")
        numbers = isinstance(value, list) and len(value) == 6 and all(
            isinstance(v, int | float) and not isinstance(v, bool) for v in value)
        if not numbers:
            raise ValueError(f"links.json signature of track {track_id} must be [class, frame, x, y, w, h]")
        signatures[track_id] = (int(value[0]), int(value[1]), float(value[2]), float(value[3]),
                                float(value[4]), float(value[5]))
    return signatures


def _signature(box: AnnotatedBox) -> Signature:
    return (int(box.cls), box.frame, round(box.x, _SIGNATURE_DECIMALS), round(box.y, _SIGNATURE_DECIMALS),
            round(box.w, _SIGNATURE_DECIMALS), round(box.h, _SIGNATURE_DECIMALS))


def signatures_of(annotation: ClipAnnotation) -> dict[int, Signature]:
    """The signature of every track: its class and first box, what survives CVAT renumbering the ids."""
    first: dict[int, AnnotatedBox] = {}
    for box in annotation.boxes:
        if box.track_id not in first or box.frame < first[box.track_id].frame:
            first[box.track_id] = box
    return {track_id: _signature(box) for track_id, box in first.items()}


def add_group(
    links: Links, ids: Sequence[int], annotation: ClipAnnotation | None
) -> tuple[Links, list[int]]:
    """The links with *ids* (the first is kept) in their group, and the requested tracks still apart.

    *annotation* is the bench annotation as last imported, where every track not yet joined is
    still a track of its own. A track newly added to the group must exist there. Every requested
    track that is there gets the signature it has there (asking again repairs a link whose track
    was edited in CVAT) and is returned, to be joined into the kept one; a track already joined is
    no longer there and is left alone. The kept track's own signature is refreshed only while
    nothing was joined into it: after that its first box may be another track's. The annotation is
    None before the first import: the tracks then have no signature and there is nothing to join yet.
    """
    keep, *others = ids
    groups = [list(group) for group in links.groups]
    group = next((g for g in groups if g[0] == keep), None)
    if group is None:
        group = [keep]
        groups.append(group)
    known = {i for existing in links.groups for i in existing}
    group += [other for other in others if other not in group]
    parsed = _parse_groups(groups)  # a track cannot be in two groups
    if annotation is None:
        return Links(parsed, dict(links.signatures)), []
    current = signatures_of(annotation)
    absent = [i for i in group if i not in known and i not in current]
    if absent:
        raise ValueError(f"el track {absent[0]} no existe en la anotación actual "
                         f"(ids de CVAT de la última importación: {_id_range(current)})")
    alone = all(i in current for i in group)  # nothing was joined into the kept track
    refreshed = {i: current[i] for i in ids if i in current and (i != keep or alone)}
    return Links(parsed, {**links.signatures, **refreshed}), [i for i in others if i in current]


def _id_range(current: Mapping[int, Signature]) -> str:
    return f"{min(current)}-{max(current)}" if current else "ninguno"


@dataclass(frozen=True)
class _Index:
    """The tracks of an annotation by id and by signature."""

    by_id: Mapping[int, Signature]
    by_signature: Mapping[Signature, list[int]]


def _index(annotation: ClipAnnotation) -> _Index:
    by_id = signatures_of(annotation)
    by_signature: dict[Signature, list[int]] = defaultdict(list)
    for track_id, signature in by_id.items():
        by_signature[signature].append(track_id)
    return _Index(by_id, by_signature)


def _locate(stored: int, signature: Signature | None, index: _Index) -> tuple[int | None, str | None]:
    """The id a linked track has in this annotation, or why it cannot be found."""
    if signature is None:
        if stored in index.by_id:
            return stored, None
        return None, (f"el track {stored} no existe en este export (CVAT numera los tracks por posición: "
                      f"borrar o fusionar uno desplaza los demás; vuelve a enlazarlo con `link`)")
    found = index.by_signature.get(signature, [])
    if len(found) == 1:  # with several alike the stored id may name the wrong one after a renumbering
        return found[0], None
    cls, frame = TrackClass(signature[0]).name.lower(), signature[1]
    if not found:
        return None, (f"no hay ningún track que empiece como el {stored} (clase {cls}, fotograma CVAT "
                      f"{frame - 1}, misma caja): ¿se editó su primera caja o se borró en CVAT?")
    return None, f"hay {len(found)} tracks idénticos al {stored} ({', '.join(map(str, found))}): no se sabe cuál es"


def apply_links(annotation: ClipAnnotation, links: Links) -> tuple[ClipAnnotation, Links, list[str]]:
    """Join each group into its first track.

    Returns the new annotation, the links renumbered to the ids their tracks have in *annotation*
    (what to store; unchanged when a track could not be found) and the warnings.
    """
    index = _index(annotation)
    located = {stored: _locate(stored, links.signatures.get(stored), index)
               for group in links.groups for stored in group}
    joined, warnings = annotation, []
    for keep, *others in links.groups:
        keep_now, why = located[keep]
        if keep_now is None:
            warnings.append(f"enlace {keep}: {why}; se ignora el enlace")
            continue
        for other in others:
            other_now, why = located[other]
            if other_now is None:
                warnings.append(f"enlace {keep}+{other}: {why}; no se une")
                continue
            joined, problems = join_tracks(joined, keep_now, [other_now])
            warnings += problems
    return joined, _renumbered(links, located), warnings


def _renumbered(links: Links, located: Mapping[int, tuple[int | None, str | None]]) -> Links:
    """The links with every track found under its id in this annotation (all or nothing)."""
    now = {stored: found if found is not None else stored for stored, (found, _) in located.items()}
    ids = [now[i] for group in links.groups for i in group]
    if len(set(ids)) != len(ids):  # an id that moved onto one that did not: keep what was stored
        return links
    return Links(tuple(tuple(now[i] for i in group) for group in links.groups),
                 {now[i]: sig for i, sig in links.signatures.items()})


def join_tracks(annotation: ClipAnnotation, keep: int, others: Sequence[int]) -> tuple[ClipAnnotation, list[str]]:
    """Move the boxes of *others* into track *keep*; a join that cannot hold is skipped with a warning."""
    boxes = list(annotation.boxes)
    attributes = dict(annotation.tracks)
    warnings: list[str] = []
    for other in others:
        problem = _conflict(boxes, attributes, keep, other)
        if problem:
            warnings.append(f"enlace {keep}+{other}: {problem}; no se une")
            continue
        boxes = [b.model_copy(update={"track_id": keep}) if b.track_id == other else b for b in boxes]
        merged = _merge_attributes(attributes.get(keep), attributes.pop(other, None))
        if merged is not None:
            attributes[keep] = merged
    return annotation.model_copy(update={"boxes": boxes, "tracks": attributes}), warnings


def join_problem(annotation: ClipAnnotation, keep: int, other: int) -> str | None:
    """Why *other* cannot be joined to *keep* (class, shared frames, contradicting attributes), or None."""
    return _conflict(list(annotation.boxes), annotation.tracks, keep, other)


def _conflict(boxes: list[AnnotatedBox], attributes: Mapping[int, TrackAttributes], keep: int, other: int) -> str | None:
    """Why *other* cannot join *keep*, or None."""
    kept = [b for b in boxes if b.track_id == keep]
    moved = [b for b in boxes if b.track_id == other]
    missing = [t for t, found in ((keep, kept), (other, moved)) if not found]
    if missing:
        return f"el track {missing[0]} no existe"
    if kept[0].cls != moved[0].cls:
        return f"clase distinta ({kept[0].cls.name} frente a {moved[0].cls.name})"
    shared = {b.frame for b in kept} & {b.frame for b in moved}
    if shared:
        return f"los tracks se solapan en el fotograma {min(shared) - 1} (numeración de CVAT)"
    clashes = _attribute_clashes(attributes.get(keep), attributes.get(other))
    if clashes:
        return "; ".join(f"{name} distinto ({a!r} en el track {keep}, {b!r} en el track {other})"
                         for name, a, b in clashes)
    return None


def _attribute_clashes(first: TrackAttributes | None, other: TrackAttributes | None) -> list[tuple[str, str, str]]:
    """(attribute, first's value, other's value) for every attribute set on both tracks and different."""
    if first is None or other is None:
        return []
    pairs = ((name, getattr(first, name), getattr(other, name)) for name in _ATTRIBUTES)
    return [(name, a, b) for name, a, b in pairs if a is not None and b is not None and a != b]


def _merge_attributes(first: TrackAttributes | None, other: TrackAttributes | None) -> TrackAttributes | None:
    """The first track's attributes completed from the other (no attribute contradicts by now)."""
    if other is None:
        return first
    if first is None:
        return other
    return TrackAttributes(**{name: getattr(first, name) or getattr(other, name) for name in _ATTRIBUTES})
