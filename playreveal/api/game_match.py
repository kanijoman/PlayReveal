"""The official match of a game: how it is chosen and taken away, and the names that it gives to the teams of the analysis (#220).

None of this commits: the caller does, together with the rest of its writes, and holds the game first (`transitions.hold`),
because the analysis in the background may be naming its teams.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status

from playreveal.api.match_schemas import GameMatchResponse
from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, OfficialMatch
from playreveal.identification.models import Team, TeamKit
from playreveal.matches.models import ChosenMatch
from playreveal.matches.sides import team_of_home
from playreveal.utils.atomic import write_bytes_atomic


def choose(game: GameSession, chosen: ChosenMatch, seen: Sequence[TeamKit], cfg: Phase1Config) -> OfficialMatch:
    """*seen* is what the teams wear, if the game is already analysed. What was said of another match does not count."""
    kept = game.official_match
    if kept is None:
        kept = game.official_match = OfficialMatch(home_team_said=False)
    elif _identity(chosen_match(kept)) != _identity(chosen):
        kept.home_team_said = False
    kept.chosen_json = chosen.model_dump_json()
    propose_home(game, seen, cfg)
    return kept


def _identity(chosen: ChosenMatch) -> tuple[str, str]:
    return chosen.competition.id, chosen.match.code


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


@contextmanager
def document_changed(game_id: str, document: dict[str, Any] | None, cfg: Phase1Config) -> Iterator[None]:
    """With *document* as the one of the game, or none. The caller commits inside: if that fails, the one before comes back.
    409, and nothing changed, if its file cannot be touched."""
    path = document_path(game_id, cfg)
    try:
        before = path.read_bytes() if path.is_file() else None
        _write(path, None if document is None else json.dumps(document, ensure_ascii=False).encode("utf-8"))
    except OSError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                            detail=f"The document of the match could not be changed; try again later ({exc})") from exc
    try:
        yield
    except BaseException:
        _write(path, before)
        raise


def _write(path: Path, content: bytes | None) -> None:
    if content is None:
        path.unlink(missing_ok=True)
    else:
        write_bytes_atomic(path, content)
