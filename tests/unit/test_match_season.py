"""A match is found by its competition and its club, whatever the stage: nobody knows by heart in which group a club is (#224)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from playreveal.api.main import app
from playreveal.api.routers.matches import match_source
from playreveal.config_matches import MatchesConfig
from playreveal.matches.archive import BasketLabArchive
from playreveal.matches.models import MatchSourceError
from playreveal.matches.season import season_matches
from tests.match_documents import LEAGUE, FakeArchive, fbcyl_document, feb_document

pytestmark = pytest.mark.unit

GROUP_A, GROUP_B = "FBCYL_JUNIOR-GRUPO_A_2026_", "FBCYL_JUNIOR-GRUPO_B_2026_"


def _feb(code: int, start: str, home: tuple[str, str], away: tuple[str, str]) -> dict[str, Any]:
    document = feb_document(code, start)
    document["HEADER"]["TEAM"] = [{"id": club, "name": name, "pts": "70"} for club, name in (home, away)]
    return document


@pytest.fixture()
def github() -> FakeArchive:
    return FakeArchive()


@pytest.fixture()
def archive(tmp_path: Path, github: FakeArchive) -> BasketLabArchive:
    return BasketLabArchive(MatchesConfig(cache_dir=tmp_path / "matches"), read=github.read)


def _clubs(archive: BasketLabArchive, federation: str, name: str) -> list[tuple[str, str, str]]:
    return [(one.code, one.home_club, one.away_club) for one in season_matches(archive, federation, name, "2026/2027")]


def test_those_of_all_the_stages_from_the_last_one(archive: BasketLabArchive, github: FakeArchive) -> None:
    github.publish(GROUP_A, [fbcyl_document("a", "Oct 3, 2026, 6:30:00 PM")])
    github.publish(GROUP_B, [fbcyl_document("b", "Dec 3, 2026, 6:30:00 PM"), fbcyl_document("c", "soon")])
    found = season_matches(archive, "fbcyl", "JUNIOR", "2026/2027")
    assert [(one.code, one.competition_id, one.stage) for one in found] == [
        ("b", GROUP_B, "GRUPO B"), ("a", GROUP_A, "GRUPO A"), ("c", GROUP_B, "GRUPO B")]
    assert season_matches(archive, "fbcyl", "JUNIOR", "2020/2021") == []


def test_a_club_of_feb_that_changes_its_sponsor_is_the_same_one(archive: BasketLabArchive, github: FakeArchive) -> None:
    github.publish(LEAGUE, [_feb(1, "03-10-2026 - 18:30", ("5", "BÀSQUET MENORCA"), ("6", "SUR")),
                            _feb(2, "10-10-2026 - 18:30", ("6", "SUR"), ("5", "TALIS MENORCA"))])
    assert _clubs(archive, "feb", "LIGA UNO") == [("2", "SUR", "TALIS MENORCA"), ("1", "TALIS MENORCA", "SUR")]
    # each match still says how the club was called that day
    assert season_matches(archive, "feb", "LIGA UNO", "2026/2027")[1].home == "BÀSQUET MENORCA"


def test_a_club_of_fbcyl_has_another_id_in_each_match(archive: BasketLabArchive, github: FakeArchive) -> None:
    other = fbcyl_document("b", "Dec 3, 2026, 6:30:00 PM")
    for team, number, key in zip(other["stats"]["teams"], (71, 72), ("localId", "visitId"), strict=True):
        team["teamIdIntern"] = other["stats"][key] = {"$numberInt": str(number)}
    github.publish(GROUP_A, [fbcyl_document("a"), other])
    assert _clubs(archive, "fbcyl", "JUNIOR") == [("b", "CLUB ESTE", "CLUB OESTE"), ("a", "CLUB ESTE", "CLUB OESTE")]


def test_a_stage_that_cannot_be_read_is_said_and_not_left_out(archive: BasketLabArchive, github: FakeArchive) -> None:
    github.publish(GROUP_A, [fbcyl_document("a")])
    archive.competitions()
    github.down = True
    with pytest.raises(MatchSourceError, match="no network"):
        season_matches(archive, "fbcyl", "JUNIOR", "2026/2027")


def test_the_api(api, archive: BasketLabArchive) -> None:
    app.dependency_overrides[match_source] = lambda: archive
    try:
        asked = {"federation": "feb", "name": "LIGA UNO", "season": "2026/2027"}
        listed = api.request("GET", "/competitions/matches", params=asked).json()
        assert [(one["code"], one["competition_id"], one["home_club"], one["home_points"]) for one in listed] == [
            ("101", LEAGUE, "CLUB NORTE", 88), ("100", LEAGUE, "CLUB NORTE", 88)]
        assert api.request("GET", "/competitions/matches", params={**asked, "name": "nope"}).status_code == 404
    finally:
        app.dependency_overrides.pop(match_source)
