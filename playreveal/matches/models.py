"""An official match, whichever federation it is of."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel

Federation = Literal["feb", "fbcyl"]


class MatchSourceError(Exception):
    """The matches cannot be read now."""


class MatchNotFoundError(Exception):
    """There is no such competition or match."""


class _Record(BaseModel):
    model_config = {"frozen": True}


class Competition(_Record):
    """A group, or a stage, of a competition in a season."""

    id: str
    federation: Federation
    name: str
    season: str  # 2026/2027
    group: str
    games: int


class MatchSummary(_Record):
    """What it takes to recognise a match in a list."""

    code: str
    date: datetime | None  # in local time, without a zone, as the federations write it
    home: str
    away: str
    home_id: str
    away_id: str
    home_points: int | None
    away_points: int | None


class SeasonMatch(MatchSummary):
    """One of those of a competition in a season, whatever its stage."""

    competition_id: str
    stage: str
    home_club: str  # how it is called now: `home` is how it was called that day
    away_club: str


class Kit(_Record):
    """As #rrggbb."""

    shirt: str
    shorts: str | None


class Player(_Record):
    id: str
    number: str | None  # text: 0 and 00 are two players
    name: str


class Club(_Record):
    id: str
    name: str
    players: list[Player]
    first_kit: Kit | None = None
    second_kit: Kit | None = None


class Match(_Record):
    code: str
    date: datetime | None
    home: Club
    away: Club
    home_points: int | None
    away_points: int | None


class ChosenMatch(_Record):
    """The one that a video is of: what a game keeps, so that it needs no network."""

    competition: Competition
    match: Match


class MatchSource(Protocol):
    """Where matches come from. All of them raise MatchSourceError if they cannot be read, and the last two
    MatchNotFoundError."""

    def competitions(self) -> list[Competition]: ...

    def matches(self, competition_id: str) -> list[MatchSummary]:
        """From the last one."""
        ...

    def match(self, competition_id: str, code: str) -> tuple[Match, dict[str, Any]]:
        """With the whole document, which has the play-by-play and the shots."""
        ...
