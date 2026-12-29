"""Request and response schemas of the official matches (#220)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from playreveal.identification.models import Team
from playreveal.matches.models import ChosenMatch


class ChooseMatchRequest(BaseModel):
    competition_id: str
    code: str


class HomeTeamRequest(BaseModel):
    team: Team


class _Response(BaseModel):
    model_config = {"from_attributes": True}


class CompetitionResponse(_Response):
    """A group, or a stage, of a competition in a season."""

    id: str
    federation: Literal["feb", "fbcyl"]
    name: str
    season: str
    group: str
    games: int


class MatchSummaryResponse(_Response):
    code: str
    date: datetime | None  # the local time of the match, without a zone
    home: str
    away: str
    home_points: int | None
    away_points: int | None


class KitResponse(_Response):
    shirt: str  # #rrggbb
    shorts: str | None


class PlayerResponse(_Response):
    id: str
    number: str | None
    name: str


class ClubResponse(_Response):
    name: str
    first_kit: KitResponse | None
    second_kit: KitResponse | None
    players: list[PlayerResponse]


class GameMatchResponse(_Response):
    """The official match that a game is of."""

    competition: CompetitionResponse
    code: str
    date: datetime | None
    home: ClubResponse
    away: ClubResponse
    home_points: int | None
    away_points: int | None
    home_team: Team | None  # which team of the analysis the home club is; null while it is not known

    @classmethod
    def of(cls, chosen: ChosenMatch, home_team: str | None) -> GameMatchResponse:
        return cls.model_validate({**dict(chosen.match), "competition": chosen.competition, "home_team": home_team})
