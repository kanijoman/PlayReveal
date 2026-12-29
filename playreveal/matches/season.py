"""All the matches of a competition in a season, whatever their stage, and which clubs play them (#224).

FEB gives each club an id, and its name changes with its sponsor. FBCYL gives it another id in each match, and it is the name that
stays. So two of them are the same club when they share either.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from playreveal.matches.models import Competition, MatchSource, MatchSummary, SeasonMatch

_AT_ONCE = 8  # stages that are downloaded together, the first time


def season_matches(source: MatchSource, federation: str, name: str, season: str) -> list[SeasonMatch]:
    """From the last one; none if there is no such competition. Raises MatchSourceError if any stage cannot be read."""
    stages = [one for one in source.competitions() if (one.federation, one.name, one.season) == (federation, name, season)]
    if not stages:
        return []
    with ThreadPoolExecutor(_AT_ONCE) as pool:
        of_each = pool.map(lambda stage: source.matches(stage.id), stages)
        played = [(stage, match) for stage, matches in zip(stages, of_each, strict=True) for match in matches]
    played.sort(key=lambda one: (one[1].date or datetime.min, one[1].code), reverse=True)
    called = _last_names(match for _, match in played)
    return [_of_season(stage, match, called) for stage, match in played]


def _of_season(stage: Competition, match: MatchSummary, called: dict[str, str]) -> SeasonMatch:
    return SeasonMatch(**dict(match), competition_id=stage.id, stage=stage.group, home_club=called[match.home], away_club=called[match.away])


def _last_names(matches: Iterable[MatchSummary]) -> dict[str, str]:
    """How the club of each name is called now. *matches* go from the last one."""
    same: dict[str, str] = {}  # each id or name -> another of the same club, up to one that is its own

    def root(key: str) -> str:
        while same.setdefault(key, key) != key:
            key = same[key]
        return key

    names: dict[str, None] = {}  # in order, from the last one
    for match in matches:
        for club_id, name in ((match.home_id, match.home), (match.away_id, match.away)):
            names[name] = None
            same[root(f"id {club_id}")] = root(f"name {name}")
    last: dict[str, str] = {}
    for name in names:
        last.setdefault(root(f"name {name}"), name)
    return {name: last[root(f"name {name}")] for name in names}
