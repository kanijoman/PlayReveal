"""The official match of a game: how it is chosen and taken away, and the names that it gives to the teams of the analysis (#220).

None of this commits: the caller does, together with the rest of its writes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from playreveal.api.match_schemas import GameMatchResponse
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, OfficialMatch
from playreveal.identification.models import Team, TeamKit
from playreveal.matches.models import ChosenMatch
from playreveal.matches.sides import team_of_home


def choose(game: GameSession, chosen: ChosenMatch, seen: Sequence[TeamKit], cfg: Phase1Config) -> OfficialMatch:
    """*seen* is what the teams wear, if the game is already analysed. What was said of another match does not count."""
    if game.official_match is None:
        game.official_match = OfficialMatch()
    game.official_match.chosen_json = chosen.model_dump_json()
    game.official_match.home_team_said = False
    propose_home(game, seen, cfg)
    return game.official_match


def take_away(game: GameSession) -> None:
    if game.official_match is not None:
        game.official_match = None
        game.team_a_name = game.team_b_name = None


def propose_home(game: GameSession, seen: Sequence[TeamKit], cfg: Phase1Config) -> None:
    """Which team is each club, by what they wear, unless somebody has said it."""
    kept = game.official_match
    if kept is None:
        return
    if not kept.home_team_said:
        kept.home_team = team_of_home(seen, chosen_match(kept).match, cfg.matches)
    _name_teams(game, kept)


def say_home(game: GameSession, kept: OfficialMatch, team: Team) -> None:
    kept.home_team, kept.home_team_said = team, True
    _name_teams(game, kept)


def told(kept: OfficialMatch) -> GameMatchResponse:
    return GameMatchResponse.of(chosen_match(kept), kept.home_team)


def chosen_match(kept: OfficialMatch) -> ChosenMatch:
    return ChosenMatch.model_validate_json(kept.chosen_json)


def _name_teams(game: GameSession, kept: OfficialMatch) -> None:
    match = chosen_match(kept).match
    home, away = match.home.name, match.away.name
    names = {None: (None, None), Team.A.value: (home, away), Team.B.value: (away, home)}
    game.team_a_name, game.team_b_name = names[kept.home_team]


def document_path(game_id: str, cfg: Phase1Config) -> Path:
    """The whole document of the match, with its play-by-play and its shots."""
    return cfg.game_dir(game_id) / "official_match.json"


def keep_document(game_id: str, document: dict[str, Any], cfg: Phase1Config) -> None:
    path = document_path(game_id, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
