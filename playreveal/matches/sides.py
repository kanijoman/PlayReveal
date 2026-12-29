"""Which of the two teams that the analysis tells apart is the home club, by what each one wears."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from playreveal.config_matches import MatchesConfig
from playreveal.identification.models import Team, TeamKit
from playreveal.matches.models import Match


def team_of_home(seen: Sequence[TeamKit], match: Match, cfg: MatchesConfig | None = None) -> Team | None:
    """The home club wears its first kit, and the visitors the first or the second (docs/evaluaciones/2026-12-28_equipos.md:
    so it was in 23 matches of 23). None if it cannot be told."""
    cfg = cfg or MatchesConfig()
    worn = {kit.team: _lab(kit.shirt) for kit in seen}
    if len(worn) < 2 or match.home.first_kit is None or match.away.first_kit is None:
        return None
    home = _lab(match.home.first_kit.shirt)
    away = [_lab(kit.shirt) for kit in (match.away.first_kit, match.away.second_kit) if kit]
    weights = np.array([cfg.lightness_weight, 1.0, 1.0])

    def distance(one: np.ndarray, other: np.ndarray) -> float:
        return float(np.linalg.norm((one - other) * weights))

    def misfit(of_home: Team, of_away: Team) -> float:
        return distance(worn[of_home], home) + min(distance(worn[of_away], kit) for kit in away)

    a_is_home, b_is_home = misfit(Team.A, Team.B), misfit(Team.B, Team.A)
    if a_is_home == b_is_home or abs(a_is_home - b_is_home) < cfg.min_difference:
        return None
    return Team.A if a_is_home < b_is_home else Team.B


def _lab(colour: str) -> np.ndarray:
    import cv2  # noqa: PLC0415 (lazy)

    rgb = np.array([[[int(colour[i:i + 2], 16) for i in (1, 3, 5)]]], dtype=np.float32) / 255
    lab: np.ndarray = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(3)
    return lab
