"""Router: the official matches there are, and the one that a game is of (#220). Choosing it is never needed to analyse."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.api import game_match
from playreveal.api.dependencies import config, db_session, game_or_404, kits_seen
from playreveal.api.match_schemas import (
    ChooseMatchRequest,
    CompetitionResponse,
    GameMatchResponse,
    HomeTeamRequest,
    SeasonMatchResponse,
)
from playreveal.api.transitions import hold
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession
from playreveal.matches.archive import BasketLabArchive
from playreveal.matches.kits import with_kits
from playreveal.matches.models import (
    ChosenMatch,
    Competition,
    MatchNotFoundError,
    MatchSource,
    MatchSourceError,
    SeasonMatch,
)
from playreveal.matches.season import season_matches

router = APIRouter(tags=["matches"])

_T = TypeVar("_T")


def match_source(cfg: Phase1Config = Depends(config)) -> MatchSource:
    """Where the matches come from. Another one only has to do what `MatchSource` says."""
    return BasketLabArchive(cfg.matches)


def _asked(ask: Callable[[], _T]) -> _T:
    try:
        return ask()
    except MatchNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except MatchSourceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/competitions", response_model=list[CompetitionResponse])
def list_competitions(source: MatchSource = Depends(match_source)) -> list[Competition]:
    return _asked(source.competitions)


@router.get("/competitions/matches", response_model=list[SeasonMatchResponse])
def list_matches(federation: str, name: str, season: str, source: MatchSource = Depends(match_source)) -> list[SeasonMatch]:
    """Those of all the stages of a competition in a season, from the last one."""
    found = _asked(lambda: season_matches(source, federation, name, season))
    if not found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"There are no matches of {name} in {season}")
    return found


@router.put("/games/{game_id}/match", response_model=GameMatchResponse)
def choose_match(
    choice: ChooseMatchRequest, game: GameSession = Depends(game_or_404), session: Session = Depends(db_session),
    source: MatchSource = Depends(match_source), cfg: Phase1Config = Depends(config),
) -> GameMatchResponse:
    """At any time, and it repeats nothing."""
    match, document = _asked(lambda: source.match(choice.competition_id, choice.code))
    competition = next(one for one in _asked(source.competitions) if one.id == choice.competition_id)
    dressed = with_kits(match, competition.federation, cfg.matches)
    hold(session, game)  # after what is asked to the network; its analysis may have ended meanwhile
    kept = game_match.choose(game, ChosenMatch(competition=competition, match=dressed), kits_seen(game), cfg)
    with game_match.document_changed(game.id, document, cfg):
        session.commit()
    return game_match.told(kept)


@router.delete("/games/{game_id}/match", status_code=status.HTTP_204_NO_CONTENT)
def forget_match(
    game: GameSession = Depends(game_or_404), session: Session = Depends(db_session), cfg: Phase1Config = Depends(config),
) -> None:
    hold(session, game)
    game_match.take_away(game)
    with game_match.document_changed(game.id, None, cfg):
        session.commit()


@router.put("/games/{game_id}/match/home", response_model=GameMatchResponse)
def say_home_team(
    said: HomeTeamRequest, game: GameSession = Depends(game_or_404), session: Session = Depends(db_session),
) -> GameMatchResponse:
    """Which team of the analysis is the home club."""
    hold(session, game)
    if game.official_match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No official match has been chosen for this game")
    game_match.say_home(game, game.official_match, said.team)
    session.commit()
    return game_match.told(game.official_match)
