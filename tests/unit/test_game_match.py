"""The official match of a game: chosen from the lists, kept with it, and what gives its teams their names (#220)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from playreveal.api.main import app
from playreveal.api.routers.matches import match_source
from playreveal.config_matches import MatchesConfig
from playreveal.export.track_exporter import TrackExporter
from playreveal.identification.models import Team, TeamKit
from playreveal.matches.archive import BasketLabArchive
from playreveal.metrics.summary import summarise
from tests.match_documents import FBCYL_LEAGUE, LEAGUE, FakeArchive
from tests.tables import rec, timeline

pytestmark = pytest.mark.unit

_SHIRTS = {"11": "#aa0000", "22": "#ffffff"}  # the home club, in red
_SEEN = [TeamKit(team=Team.A, shirt="#c0b8b0", shorts="#c0b8b0"), TeamKit(team=Team.B, shirt="#7a2a28", shorts="#7a2a28")]
_CHOICE = {"competition_id": LEAGUE, "code": "100"}


@pytest.fixture()
def github(api, tmp_path: Path) -> Iterator[FakeArchive]:
    fake = FakeArchive()
    app.dependency_overrides[match_source] = lambda: BasketLabArchive(MatchesConfig(cache_dir=tmp_path / "matches"), read=fake.read)

    def page(url: str, _timeout: float) -> str:
        return f'<path id="x_camiseta_titular_principal" fill="{_SHIRTS[url.rsplit("/", 1)[1]]}"></path>'
    with patch("playreveal.matches.kits._read", side_effect=page):
        yield fake
    app.dependency_overrides.pop(match_source)


def _finish(api, game_id: str, kits: list[TeamKit]) -> Path:
    """The files of an analysis that has ended."""
    seen = timeline([rec(1, 0, team=Team.A)], teams=kits)
    folder = api._output_dir / game_id
    TrackExporter(folder).export_summary(summarise(seen, 0.5))
    return TrackExporter(folder).export_timeline(seen)


def _analysed(api, kits: list[TeamKit] = _SEEN) -> str:
    game_id = api.make_game("DONE")
    api.update(game_id, timeline_path=str(_finish(api, game_id, kits)))
    return game_id


def _names(api, game_id: str) -> list[str | None]:
    return [team["name"] for team in api.request("GET", f"/games/{game_id}/teams").json()]


class TestTheLists:
    def test_the_competitions_and_their_matches(self, api, github: FakeArchive) -> None:
        listed = api.request("GET", "/competitions").json()
        assert {"id": LEAGUE, "federation": "feb", "name": "LIGA UNO", "season": "2026/2027", "group": "Liga Regular Único", "games": 2} in listed
        matches = api.request("GET", "/competitions/matches", params={"competition_id": LEAGUE}).json()
        assert matches[1] == {"code": "100", "date": "2026-10-03T18:30:00", "home": "CLUB NORTE", "away": "CLUB SUR",
                              "home_points": 88, "away_points": 71}

    def test_without_network_it_is_said(self, api, github: FakeArchive) -> None:
        github.down = True
        answer = api.request("GET", "/competitions")
        assert answer.status_code == 503 and "no network" in answer.json()["detail"]

    def test_one_that_does_not_exist(self, api, github: FakeArchive) -> None:
        assert api.request("GET", "/competitions/matches", params={"competition_id": "nope"}).status_code == 404


class TestChoosing:
    def test_before_the_analysis(self, api, github: FakeArchive) -> None:
        game_id = api.make_game()
        assert api.request("GET", f"/games/{game_id}").json()["match"] is None
        chosen = api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        assert chosen.status_code == 200 and chosen.json() == api.request("GET", f"/games/{game_id}").json()["match"]
        match = chosen.json()
        assert (match["competition"]["name"], match["date"], match["home_points"], match["home_team"]) == (
            "LIGA UNO", "2026-10-03T18:30:00", 88, None)
        assert match["home"]["first_kit"] == {"shirt": "#aa0000", "shorts": None}
        assert [player["number"] for player in match["home"]["players"]] == ["7", "00"]
        assert api.game(game_id).team_a_name is None  # who is A is not known yet

    def test_its_document_stays_with_the_game(self, api, github: FakeArchive) -> None:
        game_id = api.make_game()
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        github.down = True
        kept = json.loads((api._output_dir / game_id / "official_match.json").read_text(encoding="utf-8"))
        assert kept["PLAYBYPLAY"]["LINES"] and api.request("GET", f"/games/{game_id}").json()["match"]["code"] == "100"

    def test_after_the_analysis_it_names_the_teams_and_repeats_nothing(self, api, github: FakeArchive) -> None:
        game_id = _analysed(api)
        assert api.request("PUT", f"/games/{game_id}/match", json=_CHOICE).json()["home_team"] == "B"
        assert _names(api, game_id) == ["CLUB SUR", "CLUB NORTE"] and api.game(game_id).status == "DONE"

    def test_another_one_takes_its_place(self, api, github: FakeArchive) -> None:
        game_id = _analysed(api)
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        api.request("PUT", f"/games/{game_id}/match/home", json={"team": "A"})
        changed = api.request("PUT", f"/games/{game_id}/match", json={"competition_id": FBCYL_LEAGUE, "code": "6ac1"}).json()
        # FBCYL has no kits: who is who is not known, and what was said of the other match does not count
        assert (changed["home"]["name"], changed["home"]["first_kit"], changed["home_team"]) == ("CLUB ESTE", None, None)
        assert _names(api, game_id) == [None, None]

    def test_and_it_can_be_taken_away(self, api, github: FakeArchive) -> None:
        game_id = _analysed(api)
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        for _ in range(2):  # the second time there is nothing to take away
            assert api.request("DELETE", f"/games/{game_id}/match").status_code == 204
        assert api.request("GET", f"/games/{game_id}").json()["match"] is None and _names(api, game_id) == [None, None]
        assert not (api._output_dir / game_id / "official_match.json").exists()

    def test_taking_none_away_leaves_the_names_that_somebody_wrote(self, api, github: FakeArchive) -> None:
        game_id = _analysed(api)
        api.request("PUT", f"/games/{game_id}/teams", json={"a": "Amigos", "b": ""})
        api.request("DELETE", f"/games/{game_id}/match")
        assert _names(api, game_id) == ["Amigos", None]

    def test_what_cannot_be_chosen_changes_nothing(self, api, github: FakeArchive) -> None:
        game_id = api.make_game()
        assert api.request("PUT", "/games/nope/match", json=_CHOICE).status_code == 404
        assert api.request("PUT", f"/games/{game_id}/match", json={**_CHOICE, "code": "nope"}).status_code == 404
        github.down = True
        assert api.request("PUT", f"/games/{game_id}/match", json=_CHOICE).status_code == 503
        assert api.request("GET", f"/games/{game_id}").json()["match"] is None

    def test_the_game_goes_with_its_match(self, api, github: FakeArchive) -> None:
        game_id = api.make_game()
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        assert api.request("DELETE", f"/games/{game_id}").status_code == 204


class TestWhoIsWho:
    def test_they_can_be_swapped(self, api, github: FakeArchive) -> None:
        game_id = _analysed(api)
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        assert api.request("PUT", f"/games/{game_id}/match/home", json={"team": "A"}).json()["home_team"] == "A"
        assert _names(api, game_id) == ["CLUB NORTE", "CLUB SUR"]

    def test_only_with_a_match(self, api, github: FakeArchive) -> None:
        assert api.request("PUT", f"/games/{_analysed(api)}/match/home", json={"team": "A"}).status_code == 404

    @pytest.mark.parametrize(("said", "names"), [(None, ("CLUB SUR", "CLUB NORTE")), ("A", ("CLUB NORTE", "CLUB SUR"))])
    def test_the_analysis_names_them_when_it_ends_unless_somebody_said_it(self, api, github: FakeArchive, said, names) -> None:
        game_id = _analysed(api)
        api.request("PUT", f"/games/{game_id}/match", json=_CHOICE)
        if said:
            api.request("PUT", f"/games/{game_id}/match/home", json={"team": said})
        _analyse(api, game_id)
        assert (api.game(game_id).team_a_name, api.game(game_id).team_b_name) == names

    def test_a_match_chosen_while_it_is_analysed(self, api, github: FakeArchive) -> None:
        game_id = api.make_game()
        _analyse(api, game_id, meanwhile=lambda: api.request("PUT", f"/games/{game_id}/match", json=_CHOICE))
        assert (api.game(game_id).team_a_name, api.game(game_id).status) == ("CLUB SUR", "DONE")


def _analyse(api, game_id: str, meanwhile=lambda: None) -> None:
    """The analysis in the background, with a pipeline that sees _SEEN."""
    from playreveal.api.analysis_task import run_analysis
    from playreveal.config import get_config

    def run(*_args: object, **_kwargs: object) -> SimpleNamespace:
        meanwhile()
        return SimpleNamespace(success=True, timeline_path=_finish(api, game_id, _SEEN), quality_report=None, errors=[])
    with patch("playreveal.pipeline.phase1.Phase1Pipeline") as pipeline:
        pipeline.return_value.run.side_effect = run
        run_analysis(game_id, get_config())
