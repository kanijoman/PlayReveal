"""The list of games says what each card of the home shows: the match, its colours and how far the analysis has got (#225)."""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.db.models import OfficialMatch
from playreveal.matches.documents import read_match
from playreveal.matches.models import ChosenMatch, Competition, Kit
from tests.match_documents import feb_document

pytestmark = pytest.mark.unit


def _chosen() -> str:
    match = read_match(feb_document())
    match = match.model_copy(update={"home": match.home.model_copy(update={"first_kit": Kit(shirt="#aa0000", shorts=None)})})
    of = Competition(id="x", federation="feb", name="LIGA UNO", season="2026/2027", group="A", games=2)
    return ChosenMatch(competition=of, match=match).model_dump_json()


def test_a_game_with_its_match(api) -> None:
    api.make_game("DONE", official_match=OfficialMatch(chosen_json=_chosen(), home_team_said=False))
    (game,) = api.request("GET", "/games").json()
    assert game["match"] == {
        "competition": "LIGA UNO", "season": "2026/2027", "date": "2026-10-03T18:30:00", "home_points": 88, "away_points": 71,
        "home": {"name": "CLUB NORTE", "shirt": "#aa0000"}, "away": {"name": "CLUB SUR", "shirt": None}}


@pytest.mark.parametrize(("status", "pct", "left"), [("ANALYZING", 41.5, 600.0), ("DONE", None, None), ("UPLOADED", None, None)])
def test_how_far_it_has_got_only_while_it_goes_on(api, status: str, pct: float | None, left: float | None) -> None:
    api.make_game(status, analysis_progress_pct=41.5, analysis_remaining_s=600.0)
    (game,) = api.request("GET", "/games").json()
    assert (game["progress_pct"], game["remaining_s"], game["match"]) == (pct, left, None)


def test_a_game_just_uploaded_is_told_the_same_way(api, tmp_path: Path) -> None:
    from tests.unit.test_video_upload import _tiny_video, _upload

    made = _upload(api, "clip.avi", _tiny_video(tmp_path / "src.avi"), "video/x-msvideo").json()
    assert (made["match"], made["progress_pct"]) == (None, None)
