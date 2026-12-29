"""Thresholds of who is who on the court: what is kept of how each person looks, and how the teams, the referees and the rest
are told apart (#22, #70).

Part of `playreveal.config`, which gathers and re-exports it. Measured in 24 matches of as many halls, each judged with what
the others teach: docs/evaluaciones/2026-12-28_equipos.md.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class LooksConfig(BaseModel):
    """How each person looks (playreveal/identification/looks.py)."""

    model_config = {"frozen": True}

    # The half of SigLIP 2 that sees pictures (base, 256 px in patches of 32), in half precision: its folder.
    weights: Path = Path("models/looks")
    # What the people of the bench taught (scripts/learn_looks.py), which is how to read what the network sees.
    learnt: Path = Path(__file__).parent / "identification" / "looks.npz"
    # Everyone is looked at every so long (s): 98.1 % of the people end up as what they are with 0.33, 97.3 with
    # twice as long and 96.3 with three times.
    every_s: float = Field(0.33, gt=0.0)
    # People that the network sees at once.
    batch_size: int = Field(64, gt=0)


class TeamsConfig(BaseModel):
    """Who plays in each team, who referees and who is not in play (playreveal/identification/teams.py)."""

    model_config = {"frozen": True}

    # The two teams are looked for among the looks that are surely of players: as likely as this, no more hidden than this
    # by others, and this far inside the lines (m), where nobody else stands for long.
    min_player_share: float = Field(0.7, gt=0.0, lt=1.0)
    max_hidden: float = Field(0.4, gt=0.0, le=1.0)
    min_inside_m: float = Field(0.3, ge=0.0)
    # As many of them at most, which is enough, and at least; and the share of them that the smaller team has to have.
    max_looks: int = Field(20_000, gt=1)
    min_looks: int = Field(60, gt=1)
    min_team_looks_share: float = Field(0.2, gt=0.0, le=0.5)
    starts: int = Field(5, gt=0)
    # No look rules anything out: what it says is never less likely than this.
    min_role_share: float = Field(0.001, gt=0.0, lt=1.0)
    min_team_share: float = Field(0.02, gt=0.0, lt=0.5)
    # What a look at someone who is all behind others loses.
    hidden_discount: float = Field(0.8, ge=0.0, le=1.0)
    # The place counts this much next to the look. Share of the time that each stands inside the lines, in the 24 matches.
    place_weight: float = Field(0.6, ge=0.0)
    inside_player: float = Field(0.98, gt=0.0, lt=1.0)
    inside_referee: float = Field(0.61, gt=0.0, lt=1.0)
    inside_other: float = Field(0.14, gt=0.0, lt=1.0)
    # What it takes to believe that a number has gone to another person (natural logarithm of how much more likely).
    change_cost: float = Field(6.0, ge=0.0)
    # Nobody has more than these on the court. Whoever is one too many, the least sure of them, loses this much each time.
    max_players: int = Field(5, gt=0)
    max_referees: int = Field(3, gt=0)
    too_many_cost: float = Field(4.0, ge=0.0)
    # The colour of a garment is that of the people in whom it is most vivid: this share of them.
    vivid_share: float = Field(0.4, gt=0.0, le=1.0)
    # Below this (distance to grey, CIE Lab) it has no colour. Chosen by eye with the 24 matches; only what is shown depends on it.
    min_vividness: float = Field(14.0, ge=0.0)
    # Pictures that show each team in the report, from all along the match.
    pictures: int = Field(4, gt=0)
