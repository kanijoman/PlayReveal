"""People of the bench labelled by hand, one by one (#22): what each one is, without following anybody.

`bench/people.json`, in git, has for each clip [frame, x_min, y_min, x_max, y_max, "home"]: frames from 1, as in the rest of
the bench, and pixels of the video. It teaches how to tell people apart (`scripts/learn_looks.py`) and says how well a
candidate does it.
"""

from __future__ import annotations

import enum
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, Field

from playreveal.evaluation.annotations import AnnotatedBox, TrackClass
from playreveal.evaluation.bench import BenchClip


class Who(enum.StrEnum):
    HOME = "home"  # a player of the home team
    AWAY = "away"
    REFEREE = "referee"
    OTHER = "other"  # on the bench, coaches, the table, the public


class LabelledPerson(NamedTuple):
    frame: int
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    who: Who

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self[1:5]


class _People(BaseModel):
    schema_version: int = Field(1, ge=1, le=1)
    clips: dict[str, list[LabelledPerson]]


def load_people(path: Path, clips: Sequence[BenchClip]) -> dict[str, list[LabelledPerson]]:
    """Those labelled in each of the *clips*, none if there is no such file. Raises ValueError for one that does not fit in its
    clip."""
    if not path.is_file():
        return {}
    frames = {clip.id: clip.frames for clip in clips}
    labelled_in = _People.model_validate(json.loads(path.read_text(encoding="utf-8"))).clips
    people = {clip: labelled for clip, labelled in labelled_in.items() if clip in frames}
    wrong = [f"{clip}, fotograma {person.frame}" for clip, labelled in people.items() for person in labelled
             if not 1 <= person.frame <= frames[clip] or person.x_max <= person.x_min or person.y_max <= person.y_min]
    if wrong:
        raise ValueError(f"{path.name}: personas que no caben en su clip: {'; '.join(wrong[:5])}")
    return people


@dataclass(frozen=True)
class Hits:
    right: int
    total: int

    @property
    def share(self) -> float | None:
        return self.right / self.total if self.total else None


@dataclass(frozen=True)
class PeopleScores:
    """Of the labelled people, those whom a candidate takes for what they are."""

    players: Hits  # in their team
    referees: Hits
    others: Hits  # as somebody else, or left out


def people_scores(
    labelled: Sequence[LabelledPerson], boxes: Sequence[AnnotatedBox], teams: dict[int, str], *, iou_threshold: float
) -> PeopleScores | None:
    """How well the *boxes* of a candidate, with the team of each track, say what the *labelled* people are; None without them.

    A candidate does not know which team is at home: the names of its two are those that agree best with the labels.
    """
    if not labelled:
        return None
    here: dict[int, list[AnnotatedBox]] = {}
    for box in boxes:
        if box.cls not in (TrackClass.BALL, TrackClass.HOOP):
            here.setdefault(box.frame, []).append(box)
    said = [_said_of(person, here.get(person.frame, []), teams, iou_threshold) for person in labelled]
    names = sorted(set(teams.values()))
    ways = [{first: Who.HOME, second: Who.AWAY} for first in names for second in names if first != second]
    ways = ways or [dict.fromkeys(names, Who.HOME), dict.fromkeys(names, Who.AWAY)]
    return max((_scores(labelled, [way.get(what, what) for what in said]) for way in ways), key=lambda s: s.players.right)


def _said_of(person: LabelledPerson, boxes: Sequence[AnnotatedBox], teams: dict[int, str], iou_threshold: float) -> str:
    """What the candidate says of that person: the name of a team, or what else they are; nobody is somebody else."""
    best = max(boxes, key=lambda box: _overlap(person, box), default=None)
    if best is None or _overlap(person, best) < iou_threshold or best.cls is TrackClass.OTHER_PERSON:
        return Who.OTHER
    return Who.REFEREE if best.cls is TrackClass.REFEREE else teams.get(best.track_id, "")


def _overlap(person: LabelledPerson, box: AnnotatedBox) -> float:
    """Intersection over union."""
    first, second = np.array(person.box), np.array([box.x, box.y, box.x + box.w, box.y + box.h])
    shared = np.clip(np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]), 0, None).prod()
    return float(shared / ((first[2:] - first[:2]).prod() + (second[2:] - second[:2]).prod() - shared))


def _scores(labelled: Sequence[LabelledPerson], said: Sequence[str]) -> PeopleScores:
    def hits(*kinds: Who) -> Hits:
        of_these = [person.who == what for person, what in zip(labelled, said, strict=True) if person.who in kinds]
        return Hits(sum(of_these), len(of_these))

    return PeopleScores(hits(Who.HOME, Who.AWAY), hits(Who.REFEREE), hits(Who.OTHER))
