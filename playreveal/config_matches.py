"""Settings of the official matches: where they are read from and how the clubs are matched with the teams of the analysis (#220).

Part of `playreveal.config`, which gathers and re-exports it.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class MatchesConfig(BaseModel):
    """The official matches (playreveal/matches)."""

    model_config = {"frozen": True}

    # BasketLab's archive of match documents, a private repository of GitHub, and what is kept here of it.
    archive_repo: str = "kanijoman/basketlab-archive"
    cache_dir: Path = Path("data/matches")
    # The archive changes once a day: its list is asked for again when it is older than this (s).
    list_max_age_s: float = Field(3600.0, ge=0.0)
    download_timeout_s: float = Field(60.0, gt=0.0)
    # Where FEB publishes the kits of a club, by the id that it has in the documents.
    club_page: str = "https://baloncestoenvivo.feb.es/equipo/{club_id}"
    club_page_timeout_s: float = Field(10.0, gt=0.0)
    # What lightness counts next to colour when a declared shirt is compared with the one that the camera sees, whose light is
    # that of the hall. The home club is told well in 22 matches of 24 with 0.3 and in 21 with 0.6 or 1; the shorts add nothing.
    lightness_weight: float = Field(0.3, ge=0.0)
    # One way round has to fit better than the other by this much (CIE Lab), or neither is proposed.
    min_difference: float = Field(1.0, ge=0.0)
