"""Identity links: tracks of the same person that CVAT holds apart (#91).

After a replay or a cut the same person comes back as a new track, and merging in CVAT drops
the attributes. A link group `[keep, other, ...]` is stored in the bench (links.json, a manual
part kept by every import) and applied to each imported annotation: the boxes of the other
tracks move to `keep`, whose attributes win and are completed from the others. A link that
cannot hold (overlapping frames, different class, contradicting attribute) is skipped with a
warning, never silently forced.
"""

from __future__ import annotations

from playreveal.evaluation.annotations import AnnotatedBox, ClipAnnotation, TrackAttributes

_ATTRIBUTES = ("team", "jersey", "name")


def parse_links(raw: object) -> list[list[int]]:
    """Validate the content of links.json: a list of groups of at least two distinct track ids."""
    if not isinstance(raw, list):
        raise ValueError("links.json must be a list of groups of track ids")
    seen: set[int] = set()
    groups: list[list[int]] = []
    for group in raw:
        ids = group if isinstance(group, list) else None
        if ids is None or len(ids) < 2 or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise ValueError(f"link group {group!r} needs at least two integer track ids")
        if len(set(ids)) != len(ids) or seen & set(ids):
            raise ValueError(f"link group {group!r} repeats a track id")
        seen.update(ids)
        groups.append(list(ids))
    return groups


def apply_links(annotation: ClipAnnotation, links: list[list[int]]) -> tuple[ClipAnnotation, list[str]]:
    """Join each link group into its first track; returns the new annotation and the warnings."""
    boxes = list(annotation.boxes)
    attributes = dict(annotation.tracks)
    warnings: list[str] = []
    for keep, *others in links:
        if not any(b.track_id == keep for b in boxes):
            warnings.append(f"enlace {keep}: el track {keep} no existe; se ignora el enlace")
            continue
        for other in others:
            moved = [b for b in boxes if b.track_id == other]
            if not moved:
                continue  # already joined by an earlier import
            problem = _conflict(boxes, keep, other, moved)
            if problem:
                warnings.append(f"enlace {keep}+{other}: {problem}; no se une")
                continue
            boxes = [b.model_copy(update={"track_id": keep}) if b.track_id == other else b for b in boxes]
            merged, clashes = _merge_attributes(attributes.get(keep), attributes.pop(other, None))
            if merged is not None:
                attributes[keep] = merged
            warnings += [f"enlace {keep}+{other}: {a} distinto ({v!r} en el track {other}); "
                         f"se queda {w!r} del track {keep}" for a, w, v in clashes]
    return annotation.model_copy(update={"boxes": boxes, "tracks": attributes}), warnings


def _conflict(boxes: list[AnnotatedBox], keep: int, other: int, moved: list[AnnotatedBox]) -> str | None:
    kept = [b for b in boxes if b.track_id == keep]
    if kept[0].cls != moved[0].cls:
        return f"clase distinta ({kept[0].cls.name} frente a {moved[0].cls.name})"
    shared = {b.frame for b in kept} & {b.frame for b in moved}
    if shared:
        return f"los tracks se solapan en el fotograma {min(shared) - 1} (numeración de CVAT)"
    return None


def _merge_attributes(
    first: TrackAttributes | None, other: TrackAttributes | None,
) -> tuple[TrackAttributes | None, list[tuple[str, object, object]]]:
    """Attributes of the first track completed from the other; the clashes (kept, dropped)."""
    if other is None:
        return first, []
    if first is None:
        return other, []
    merged: dict[str, str | None] = {}
    clashes: list[tuple[str, object, object]] = []
    for name in _ATTRIBUTES:
        a, b = getattr(first, name), getattr(other, name)
        merged[name] = a if a is not None else b
        if a is not None and b is not None and a != b:
            clashes.append((name, a, b))
    return TrackAttributes(**merged), clashes
