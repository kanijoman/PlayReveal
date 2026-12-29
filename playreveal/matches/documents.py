"""The match documents that BasketLab keeps, those of FEB and those of FBCYL, read as the same thing.

The reference of their fields is docs/DATA_FORMATS.md of BasketLab.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from playreveal.matches.models import Club, Match, MatchSummary, Player

Document = dict[str, Any]

_WRAPPED = {"$numberInt": int, "$numberLong": int, "$numberDouble": float}


def unwrap(value: Any) -> Any:
    """Plain JSON of what MongoDB exports, which says of each number of which type it is."""
    if isinstance(value, list):
        return [unwrap(one) for one in value]
    if not isinstance(value, dict):
        return value
    if len(value) == 1:
        (key, inside), = value.items()
        if key in _WRAPPED:
            return _WRAPPED[key](inside)
    return {key: unwrap(one) for key, one in value.items()}


def read_match(document: Document) -> Match:
    """Raises ValueError if it is not that of a match."""
    try:
        return _fbcyl(unwrap(document)) if "stats" in document else _feb(unwrap(document))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"The document {unwrap(document.get('_id'))} is not that of a match ({exc!r})") from exc


def read_summary(document: Document) -> MatchSummary:
    """The same, without the players. Raises ValueError if it is not that of a match."""
    match = read_match(document)
    return MatchSummary(code=match.code, date=match.date, home=match.home.name, away=match.away.name,
                        home_id=match.home.id, away_id=match.away.id,
                        home_points=match.home_points, away_points=match.away_points)


def _feb(document: Document) -> Match:
    header = document["HEADER"]
    home, away = header["TEAM"]  # the home club comes first
    players = {str(team["id"]): team.get("PLAYER") or [] for team in (document.get("BOXSCORE") or {}).get("TEAM") or []}

    def club(team: Document) -> Club:
        of = [Player(id=str(one["id"]), number=_text(one.get("no")), name=one["name"].strip()) for one in players.get(str(team["id"]), [])]
        return Club(id=str(team["id"]), name=team["name"].strip(), players=of)

    return Match(code=str(document["_id"]), date=_date(header.get("starttime"), "%d-%m-%Y - %H:%M"), home=club(home), away=club(away),
                 home_points=_points(home.get("pts")), away_points=_points(away.get("pts")))


def _fbcyl(document: Document) -> Match:
    stats = document["stats"]
    first, second = stats["teams"]
    home, away = (second, first) if second["teamIdIntern"] == stats.get("localId") else (first, second)

    def club(team: Document) -> Club:
        of = [Player(id=str(one.get("uuid") or one["actorId"]), number=_text(one.get("dorsal")), name=one["name"].strip())
              for one in team.get("players") or []]
        return Club(id=str(team["teamIdIntern"]), name=team["name"].strip(), players=of)

    # "Oct 3, 2026, 6:30:00 PM", with or without the second comma, and with a narrow space before PM
    written = " ".join((stats.get("time") or "").replace(",", " ").split())
    return Match(code=str(document["_id"]), date=_date(written, "%b %d %Y %I:%M:%S %p"), home=club(home), away=club(away),
                 home_points=_points((home.get("data") or {}).get("score")), away_points=_points((away.get("data") or {}).get("score")))


def _date(written: str | None, form: str) -> datetime | None:
    try:
        return datetime.strptime((written or "").strip(), form)
    except ValueError:
        return None


def _points(written: Any) -> int | None:
    return int(written) if written not in (None, "") else None


def _text(written: Any) -> str | None:
    return None if written is None else str(written).strip() or None
