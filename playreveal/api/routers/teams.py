"""Router: the two teams of an analysed game (GET, and PUT for their names).

The analysis tells them apart by itself (#219). Which club each one is only matters to whoever reads the report, so it
can be said at any time, and saying it repeats nothing.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session, game_or_404, summary_or_error
from playreveal.api.schemas import TeamNamesRequest, TeamResponse
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession
from playreveal.export.models import TimelineSummary
from playreveal.export.team_pictures import team_pictures
from playreveal.identification.models import Team

router = APIRouter(prefix="/games/{game_id}/teams", tags=["teams"])


@router.get("", response_model=list[TeamResponse])
def get_teams(
    game: GameSession = Depends(game_or_404), summary: TimelineSummary = Depends(summary_or_error), cfg: Phase1Config = Depends(config),
) -> list[TeamResponse]:
    """Both, or none if the analysis could not tell them apart."""
    return [TeamResponse(team=kit.team, name=game.team_a_name if kit.team is Team.A else game.team_b_name, shirt=kit.shirt,
                         shorts=kit.shorts, picture_urls=[_url(game.id, path) for path in team_pictures(cfg.game_dir(game.id), kit.team)])
            for kit in summary.teams]


def _url(game_id: str, picture: Path) -> str:
    """Another one when the picture changes, or the browser would go on showing that of the analysis before."""
    return f"/media/{game_id}/{picture.parent.name}/{picture.name}?v={picture.stat().st_mtime_ns}"


@router.put("", response_model=list[TeamResponse])
def name_teams(
    names: TeamNamesRequest, game: GameSession = Depends(game_or_404), session: Session = Depends(db_session),
    summary: TimelineSummary = Depends(summary_or_error), cfg: Phase1Config = Depends(config),
) -> list[TeamResponse]:
    game.team_a_name, game.team_b_name = names.a, names.b
    session.commit()
    return get_teams(game, summary, cfg)
