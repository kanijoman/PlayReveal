"""The kits that each club declares to FEB, which are drawn in its public page. FBCYL has none that is known."""

from __future__ import annotations

import logging
import re
import urllib.request
from collections.abc import Callable
from http.client import HTTPException

from playreveal.config_matches import MatchesConfig
from playreveal.matches.models import Club, Federation, Kit, Match

logger = logging.getLogger(__name__)

_GARMENT = re.compile(r'<path id="[^"]*?(camiseta|pantalon)_(titular|reserva)_principal"([^>]*)>')
_COLOUR = re.compile(r'\bfill="(#[0-9a-fA-F]{6})"')


def with_kits(match: Match, federation: Federation, cfg: MatchesConfig, read: Callable[[str], str] | None = None) -> Match:
    """The match with what its clubs wear. A page that cannot be read leaves its club without: they only help."""
    if federation != "feb":
        return match

    def dressed(club: Club) -> Club:
        try:
            page = (read or (lambda url: _read(url, cfg.club_page_timeout_s)))(cfg.club_page.format(club_id=club.id))
        except (OSError, HTTPException) as exc:  # the second, for an answer cut short
            logger.warning("The kits of %s cannot be read: %s", club.name, exc)
            return club
        first, second = parse_kits(page)
        return club.model_copy(update={"first_kit": first, "second_kit": second})

    return match.model_copy(update={"home": dressed(match.home), "away": dressed(match.away)})


def parse_kits(page: str) -> tuple[Kit | None, Kit | None]:
    """The first one and the second one, of those that are drawn."""
    colours = {(garment, kit): colour[1].lower() for garment, kit, attributes in _GARMENT.findall(page)
               if (colour := _COLOUR.search(attributes))}

    def kit(name: str) -> Kit | None:
        shirt = colours.get(("camiseta", name))
        return Kit(shirt=shirt, shorts=colours.get(("pantalon", name))) if shirt else None

    return kit("titular"), kit("reserva")


def _read(url: str, timeout_s: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout_s) as answer:
        content: bytes = answer.read()
    return content.decode("utf-8", "replace")
