"""Consistency warnings for a clip's person annotations (conventions in docs/DATA_FORMATS.md).

Pure and non-blocking: an annotation that breaks a convention is still imported, but the
person who corrected it in CVAT is told what to fix.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping

from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    SegmentKind,
    TrackAttributes,
    TrackClass,
)
from playreveal.evaluation.court_check import MIN_CHECKED_NODES, deviating_landmarks
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS
from playreveal.evaluation.links import join_problem

MAX_PLAYER_TEAMS = 2
_PEOPLE = (TrackClass.PLAYER, TrackClass.REFEREE, TrackClass.OTHER_PERSON)
_REFEREE_NAME = re.compile(r"^Árbitro \d+$")


def _ids(tracks: list[int]) -> str:
    return ", ".join(str(t) for t in sorted(tracks))


def live_view(annotation: ClipAnnotation) -> ClipAnnotation:
    """The annotation restricted to live play, when the clip declares segments.

    Replays and wipes are not annotated, so people warnings (missing team, crowds, duplicates,
    merge hints) only make sense on live frames. Without segments every frame counts.
    """
    if not annotation.segments:
        return annotation
    boxes = [b for b in annotation.boxes if annotation.segment_kind(b.frame) == SegmentKind.LIVE]
    present = {b.track_id for b in boxes}
    return annotation.model_copy(update={
        "boxes": boxes, "tracks": {t: a for t, a in annotation.tracks.items() if t in present}})


def role_from_attributes(attrs: TrackAttributes) -> TrackClass | None:
    """The role a track's attributes point to, if they point to one clearly.

    A name «Árbitro N» only exists for referees; a team or a jersey only for players. Both
    kinds of evidence together are contradictory (nothing is inferred), and so is a name alone.
    """
    referee = bool(attrs.name and _REFEREE_NAME.match(attrs.name))
    player = bool(attrs.team or attrs.jersey)
    if referee == player:
        return None
    return TrackClass.REFEREE if referee else TrackClass.PLAYER


def attributes_compatible(a: TrackAttributes, b: TrackAttributes) -> bool:
    """False when team, jersey or name are set on both tracks and differ: two different people."""
    return all(getattr(a, f) is None or getattr(b, f) is None or getattr(a, f) == getattr(b, f)
               for f in ("team", "jersey", "name"))


def annotation_warnings(annotation: ClipAnnotation) -> list[str]:
    """One warning per broken convention, naming the offending tracks (empty = consistent)."""
    classes: dict[int, TrackClass] = {}
    for box in annotation.boxes:
        classes.setdefault(box.track_id, box.cls)
    empty = TrackAttributes()
    players = {t: annotation.tracks.get(t, empty) for t, c in classes.items() if c == TrackClass.PLAYER}
    referees = {t: annotation.tracks.get(t, empty) for t, c in classes.items() if c == TrackClass.REFEREE}

    warnings: list[str] = []
    with_team = [t for t, a in referees.items() if a.team]
    if with_team:
        warnings.append(f"árbitro con team (debe ir vacío): tracks {_ids(with_team)}")
    bad_name = [t for t, a in referees.items() if a.name and not _REFEREE_NAME.match(a.name)]
    if bad_name:
        warnings.append(f"nombre de árbitro que no sigue «Árbitro N»: tracks {_ids(bad_name)}")
    referee_named = [t for t, a in players.items() if a.name and _REFEREE_NAME.match(a.name)]
    if referee_named:
        warnings.append(f"jugador con nombre de árbitro (¿la clase o el nombre están mal?): tracks {_ids(referee_named)}")
    with_jersey = [t for t, a in referees.items() if a.jersey]
    if with_jersey:
        warnings.append(f"árbitro con dorsal (¿es un jugador?): tracks {_ids(with_jersey)}")
    no_team = [t for t, a in players.items() if not a.team]
    if no_team:
        warnings.append(f"jugador sin team: tracks {_ids(no_team)}")
    by_team: dict[str, list[int]] = defaultdict(list)
    for t, a in players.items():
        if a.team:
            by_team[a.team].append(t)
    if len(by_team) > MAX_PLAYER_TEAMS:
        listing = "; ".join(f"{team} ({_ids(ts)})" for team, ts in sorted(by_team.items()))
        warnings.append(f"{len(by_team)} equipos distintos entre los jugadores (como máximo {MAX_PLAYER_TEAMS}): {listing}")
    return warnings


def keypoint_warnings(
    keypoints: Mapping[int, Mapping[str, tuple[float, float]]], *, deviation_px: float
) -> list[str]:
    """Warnings about court keypoints: keyframes too sparse to calibrate and misplaced nodes.

    Frames are the bench's (1-based); each warning also gives CVAT's (0-based) number.
    """
    warnings: list[str] = []
    sparse = [(f, len(nodes)) for f, nodes in sorted(keypoints.items()) if len(nodes) < MIN_PLACED_POINTS]
    if sparse:
        listing = ", ".join(f"{f} ({n} {'nodo' if n == 1 else 'nodos'})" for f, n in sparse)
        warnings.append(f"fotogramas clave con menos de {MIN_PLACED_POINTS} nodos (no sirven para calibrar; "
                        f"numeración del banco, en CVAT resta 1): {listing}")
    for frame, nodes in sorted(keypoints.items()):
        if len(nodes) < MIN_CHECKED_NODES:
            continue
        found = deviating_landmarks(nodes, threshold_px=deviation_px)
        if found:
            detail = ", ".join(f"{name} ({dev:.0f} px)" for name, dev in found)
            warnings.append(f"fotograma {frame} (CVAT {frame - 1}): nodos desviados de lo que predicen "
                            f"los demás (más de {deviation_px:g} px): {detail}")
    return warnings


def _cvat_ranges(frames: Iterable[int]) -> str:
    """Bench frames (1-based) as CVAT ranges (0-based): «10-25, 40»."""
    ordered = sorted(set(frames))
    runs: list[list[int]] = []
    for f in ordered:
        if runs and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return ", ".join(str(a - 1) if a == b else f"{a - 1}-{b - 1}" for a, b in runs)


_ROLE_PLURAL = {TrackClass.REFEREE: "árbitros", TrackClass.PLAYER: "jugadores", TrackClass.BALL: "balones"}


def _noun(cls: TrackClass, limit: int) -> str:
    return "balón" if cls == TrackClass.BALL and limit == 1 else _ROLE_PLURAL[cls]


def crowd_warnings(annotation: ClipAnnotation, *, limits: Mapping[TrackClass, int]) -> list[str]:
    """Frames with more people of a class on screen than the rules allow on court at once.

    More referees or players than the limit means a wrong class or a duplicate box (the count in
    view changes along a clip, so only the rule limits are checked). The same for balls: the bench
    scores one ball per frame, so a second one (a cart ball) is not to be annotated.
    """
    warnings: list[str] = []
    for cls, limit in limits.items():
        per_frame: dict[int, set[int]] = defaultdict(set)
        for box in annotation.boxes:
            if box.cls == cls:
                per_frame[box.frame].add(box.track_id)
        over = {f: ids for f, ids in per_frame.items() if len(ids) > limit}
        if over:
            peak = max(len(ids) for ids in over.values())
            warnings.append(
                f"más de {limit} {_noun(cls, limit)} a la vez en los fotogramas CVAT {_cvat_ranges(over)} "
                f"({peak} a la vez como máximo): tracks {_ids(sorted(set().union(*over.values())))}")
    return warnings


def _iou(a: AnnotatedBox, b: AnnotatedBox) -> float:
    iw = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    ih = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


def duplicate_warnings(
    annotation: ClipAnnotation, *, iou_threshold: float, min_frames: int, min_share: float
) -> list[str]:
    """Pairs of people whose boxes are almost the same on at least *min_frames* frames.

    A duplicate coincides in (nearly) all the frames the two tracks share; two people who overlap
    in an occlusion separate again. So the coinciding frames must also be at least *min_share* of
    the frames both tracks exist in (#154).
    """
    by_frame: dict[int, list[AnnotatedBox]] = defaultdict(list)
    track_frames: dict[int, set[int]] = defaultdict(set)
    for box in annotation.boxes:
        if box.cls in _PEOPLE:
            by_frame[box.frame].append(box)
            track_frames[box.track_id].add(box.frame)
    shared: dict[tuple[int, int], list[int]] = defaultdict(list)
    empty = TrackAttributes()
    for frame, boxes in by_frame.items():
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if a.track_id != b.track_id and _iou(a, b) >= iou_threshold and attributes_compatible(
                        annotation.tracks.get(a.track_id, empty), annotation.tracks.get(b.track_id, empty)):
                    shared[tuple(sorted((a.track_id, b.track_id)))].append(frame)  # type: ignore[index]
    return [f"tracks {a} y {b} con cajas casi idénticas (IoU de al menos {iou_threshold:g}) en los fotogramas CVAT "
            f"{_cvat_ranges(frames)}: ¿caja duplicada? borra o reclasifica una de las dos"
            for (a, b), frames in sorted(shared.items())
            if len(frames) >= min_frames and len(frames) >= min_share * len(track_frames[a] & track_frames[b])]


def _listing(ids: list[int]) -> str:
    return " y ".join(str(t) for t in ids) if len(ids) == 2 else ", ".join(str(t) for t in ids)


def identity_warnings(annotation: ClipAnnotation) -> list[str]:
    """People the attributes say are one person but that are still separate tracks (#125).

    Team and jersey together (a jersey alone repeats across teams) or a name identify a person.
    Tracks of one identity that never share a frame are fragments to link (`cvat_bench.py link`),
    as long as `link` would accept them; tracks that do share frames cannot be one person (a wrong
    jersey, or a duplicated box).
    """
    frames: dict[int, set[int]] = defaultdict(set)
    for box in annotation.boxes:
        if box.cls in (TrackClass.PLAYER, TrackClass.REFEREE):
            frames[box.track_id].add(box.frame)
    identities: dict[str, set[int]] = defaultdict(set)
    for track_id, attrs in annotation.tracks.items():
        if track_id not in frames:
            continue
        if attrs.team and attrs.jersey:
            identities[f"team={attrs.team} jersey={attrs.jersey}"].add(track_id)
        if attrs.name:
            identities[f"name={attrs.name}"].add(track_id)
    warnings: list[str] = []
    reported: set[frozenset[int]] = set()
    for label, ids in sorted(identities.items()):
        if len(ids) < 2 or frozenset(ids) in reported:
            continue
        reported.add(frozenset(ids))
        ordered = sorted(ids, key=lambda t: min(frames[t]))
        together = {f for i, a in enumerate(ordered) for b in ordered[i + 1:] for f in frames[a] & frames[b]}
        if together:
            warnings.append(f"tracks {_listing(ordered)} comparten {label} pero coinciden en el tiempo (fotogramas "
                            f"CVAT {_cvat_ranges(together)}): una misma persona no sale dos veces a la vez "
                            f"(¿dorsal mal puesto o caja duplicada?)")
        else:
            warnings += _link_advice(annotation, label, ordered)
    return warnings


def _link_advice(annotation: ClipAnnotation, label: str, ordered: list[int]) -> list[str]:
    """The `link` command for each set of tracks that `link` accepts to join; the rest, what contradicts."""
    fragments: list[list[int]] = []
    for track in ordered:
        home = next((f for f in fragments if all(join_problem(annotation, a, track) is None for a in f)), None)
        if home is None:
            fragments.append([track])
        else:
            home.append(track)
    advice = [f"tracks {_listing(f)} son la misma persona por sus atributos ({label}) y siguen separados: enlázalos "
              f"con `scripts/cvat_bench.py link {annotation.clip_id} {':'.join(str(t) for t in f)}`"
              for f in fragments if len(f) > 1]
    if len(fragments) > 1:
        other = fragments[1][0]
        first, why = next((a, problem) for a in fragments[0] if (problem := join_problem(annotation, a, other)))
        advice.append(f"tracks {_listing([first, other])} comparten {label} pero no pueden ser la misma persona "
                      f"({why}): corrige el atributo que esté mal")
    return advice
