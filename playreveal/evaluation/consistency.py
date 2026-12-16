"""Consistency warnings for a clip's person annotations (conventions in docs/DATA_FORMATS.md).

Pure and non-blocking: an annotation that breaks a convention is still imported, but the
person who corrected it in CVAT is told what to fix.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping

from playreveal.evaluation.annotations import ClipAnnotation, TrackAttributes, TrackClass
from playreveal.evaluation.court_check import MIN_CHECKED_NODES, deviating_landmarks
from playreveal.evaluation.court_draft import MIN_PLACED_POINTS

MAX_PLAYER_TEAMS = 2
_REFEREE_NAME = re.compile(r"^Árbitro \d+$")


def _ids(tracks: list[int]) -> str:
    return ", ".join(str(t) for t in sorted(tracks))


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
