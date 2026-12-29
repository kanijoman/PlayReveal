"""The official matches: read from BasketLab's archive, with the kits that each club declares, and which of the two teams of the
analysis is each club (#220)."""

from __future__ import annotations

import gzip
import subprocess
from datetime import datetime
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch

import pytest

from playreveal.config_matches import MatchesConfig
from playreveal.identification.models import Team, TeamKit
from playreveal.matches.archive import BasketLabArchive, read_from_github
from playreveal.matches.documents import read_match, read_summary
from playreveal.matches.kits import parse_kits, with_kits
from playreveal.matches.models import Kit, MatchNotFoundError, MatchSourceError
from playreveal.matches.sides import team_of_home
from tests.match_documents import FBCYL_LEAGUE, LEAGUE, FakeArchive, fbcyl_document, feb_document

pytestmark = pytest.mark.unit


@pytest.fixture()
def github() -> FakeArchive:
    return FakeArchive()


@pytest.fixture()
def cfg(tmp_path: Path) -> MatchesConfig:
    return MatchesConfig(cache_dir=tmp_path / "matches")


@pytest.fixture()
def archive(cfg: MatchesConfig, github: FakeArchive) -> BasketLabArchive:
    return BasketLabArchive(cfg, read=github.read)


class TestDocuments:
    def test_a_match_of_feb(self) -> None:
        match = read_match(feb_document())
        assert (match.code, match.date, match.home_points, match.away_points) == ("100", datetime(2026, 10, 3, 18, 30), 88, 71)
        assert (match.home.id, match.home.name, match.away.name) == ("11", "CLUB NORTE", "CLUB SUR")
        # 00 is not 0, and a player may have no number
        assert [(p.id, p.number, p.name) for p in match.home.players] == [("901", "7", "A. UNO"), ("902", "00", "B. DOS")]
        assert match.away.players[0].number is None

    def test_a_match_of_fbcyl(self) -> None:
        match = read_match(fbcyl_document())
        assert (match.code, match.date, match.home_points, match.away_points) == ("6ac1", datetime(2026, 10, 3, 18, 30), 81, 50)
        assert (match.home.name, match.away.name) == ("CLUB ESTE", "CLUB OESTE")
        assert [(p.id, p.number) for p in match.home.players] == [("u1", "9")]

    @pytest.mark.parametrize(("local", "home"), [(1, "CLUB ESTE"), (2, "CLUB OESTE")])
    def test_the_home_club_of_fbcyl_is_the_one_it_says(self, local: int, home: str) -> None:
        document = fbcyl_document()
        document["stats"]["localId"] = {"$numberInt": str(local)}
        assert read_match(document).home.name == read_summary(document).home == home

    @pytest.mark.parametrize("written", ["Oct 4, 2025 7:00:00 PM", "Oct 4, 2025, 7:00:00\u202fPM"])
    def test_the_two_ways_fbcyl_writes_a_date(self, written: str) -> None:
        assert read_summary(fbcyl_document(time=written)).date == datetime(2025, 10, 4, 19, 0)

    @pytest.mark.parametrize("document", [feb_document(start=""), fbcyl_document(time="soon")])
    def test_a_date_that_cannot_be_read_is_not_known(self, document: dict) -> None:
        assert read_summary(document).date is None

    def test_what_is_not_a_match_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="100"):
            read_match({**feb_document(), "HEADER": None})


class TestArchive:
    def test_the_competitions_by_their_names(self, archive: BasketLabArchive) -> None:
        feb, fbcyl = sorted(archive.competitions(), key=lambda one: one.federation, reverse=True)
        assert (feb.id, feb.name, feb.season, feb.group, feb.games) == (LEAGUE, "LIGA UNO", "2026/2027", "Liga Regular Único", 2)
        # FBCYL's have no labels: all there is is the name of the file
        assert (fbcyl.id, fbcyl.name, fbcyl.season, fbcyl.group) == (
            FBCYL_LEAGUE, "1ª DIV CADETE FEM - FASE PREVIA", "2026/2027", "GRUPO A")

    @pytest.mark.parametrize(("file", "name", "group"), [
        ("FBCYL_1ª_FASE_-_LIGA_REGULAR_1ª_DIV_CAD_FEM_-GRUPO_A1_G7294_2026_", "1ª FASE - LIGA REGULAR 1ª DIV CAD FEM", "GRUPO A1"),
        ("FBCYL_1ª_FASE-GRUPO_A-1_2026_", "1ª FASE", "GRUPO A-1"), ("FBCYL_OTRA_COSA", "FBCYL OTRA COSA", "")])
    def test_what_the_names_of_fbcyl_say(self, archive: BasketLabArchive, github: FakeArchive, file: str, name: str, group: str) -> None:
        github.publish(file, [fbcyl_document()])
        assert [(one.name, one.group) for one in archive.competitions() if one.id == file] == [(name, group)]

    def test_the_matches_of_a_competition_from_the_last_one(self, archive: BasketLabArchive) -> None:
        assert [(one.code, one.home, one.away) for one in archive.matches(LEAGUE)] == [
            ("101", "CLUB NORTE", "CLUB SUR"), ("100", "CLUB NORTE", "CLUB SUR")]

    def test_a_match_comes_with_its_document(self, archive: BasketLabArchive) -> None:
        match, document = archive.match(LEAGUE, "100")
        assert match.code == "100" and document["_id"] == 100  # without the wrapping of MongoDB
        assert document["PLAYBYPLAY"]["LINES"][0]["time"] == "10:00"

    def test_what_is_not_there(self, archive: BasketLabArchive) -> None:
        for ask in (lambda: archive.matches("nope"), lambda: archive.match(LEAGUE, "nope")):
            with pytest.raises(MatchNotFoundError):
                ask()

    def test_a_match_that_cannot_be_read_does_not_hide_the_others(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        github.publish(LEAGUE, [feb_document(100), {**feb_document(101), "HEADER": None}])
        assert [one.code for one in archive.matches(LEAGUE)] == ["100"]

    def test_nothing_is_asked_twice(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        for _ in range(2):
            archive.competitions()
            archive.matches(LEAGUE)
        assert len(github.asked) == len(set(github.asked)) == 3

    def test_without_network_what_was_read_still_serves(self, cfg: MatchesConfig, github: FakeArchive) -> None:
        BasketLabArchive(cfg, read=github.read).matches(LEAGUE)
        github.down = True
        later = BasketLabArchive(cfg.model_copy(update={"list_max_age_s": 0.0}), read=github.read)
        assert len(later.matches(LEAGUE)) == 2
        with pytest.raises(MatchSourceError, match="no network"):
            later.matches(FBCYL_LEAGUE)

    def test_a_new_version_takes_the_place_of_the_one_before(self, cfg: MatchesConfig, github: FakeArchive) -> None:
        always = BasketLabArchive(cfg.model_copy(update={"list_max_age_s": 0.0}), read=github.read)
        always.matches(LEAGUE)
        github.publish(LEAGUE, [feb_document(100)])
        assert len(always.matches(LEAGUE)) == 1
        assert len([path for path in cfg.cache_dir.iterdir() if path.name not in ("archive.json", "COLLECTION_META.jsonl.gz")]) == 1

    def test_published_again_since_the_list_was_read(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        archive.competitions()
        github.publish(LEAGUE, [feb_document(100)])
        assert len(archive.matches(LEAGUE)) == 1  # the list is read again: that file is not the one it says

    def test_a_file_cut_short_is_not_kept(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        file = next(name for name in github.files if name.startswith("LIGA"))
        whole, github.files[file] = github.files[file], b"half"
        with pytest.raises(MatchSourceError):
            archive.matches(LEAGUE)
        github.files[file] = whole
        assert len(archive.matches(LEAGUE)) == 2

    def test_a_new_version_that_cannot_be_downloaded_leaves_the_one_before_regression(
            self, cfg: MatchesConfig, github: FakeArchive) -> None:
        """The list said that there was another version, and without network the one in disk was not used."""
        always = BasketLabArchive(cfg.model_copy(update={"list_max_age_s": 0.0}), read=github.read)
        always.matches(LEAGUE)
        github.publish(LEAGUE, [feb_document(100)])
        always.competitions()
        github.down = True
        assert len(always.matches(LEAGUE)) == 2

    def test_the_list_is_not_lost_if_it_cannot_be_read_again_regression(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        """With a file that was not the one of the list, the list was deleted before there was another."""
        archive.competitions()
        github.publish(LEAGUE, [feb_document(100)])

        def read(path: str) -> bytes:
            content = FakeArchive.read(github, path)
            github.down = True  # the network goes after the first file
            return content
        with patch.object(archive, "_read", read), pytest.raises(MatchSourceError):
            archive.matches(LEAGUE)
        assert len(archive.competitions()) == 2

    def test_two_requests_for_the_same_competition_regression(self, cfg: MatchesConfig, github: FakeArchive) -> None:
        """The second one deleted the file that the first had just kept, and that a third could be about to read."""
        other, deleted = BasketLabArchive(cfg, read=github.read), []

        def read(path: str) -> bytes:
            if path.startswith("LIGA"):
                other.matches(LEAGUE)  # the other one gets there first
            return github.read(path)
        with patch.object(Path, "unlink", autospec=True, side_effect=lambda path, missing_ok=False: deleted.append(path.name)):
            assert len(BasketLabArchive(cfg, read=read).matches(LEAGUE)) == 2
        assert [name for name in deleted if not name.endswith(".tmp")] == []

    def test_a_copy_that_cannot_be_kept_does_not_stop_anything(self, archive: BasketLabArchive) -> None:
        with patch("os.replace", side_effect=PermissionError("in use")):
            assert len(archive.matches(LEAGUE)) == 2

    @pytest.mark.parametrize("content", [
        b"not gzip", gzip.compress(b"{}")[:-9], gzip.compress(b'{"_id": 1}\n{half'), gzip.compress(b"\xff"),
    ], ids=["not gzip", "cut short", "half a line", "not text"])
    def test_a_damaged_file_is_said_regression(self, archive: BasketLabArchive, cfg: MatchesConfig, content: bytes) -> None:
        """It was a 500: neither gzip's errors nor JSON's are the ones of a source of matches."""
        archive.matches(LEAGUE)
        kept = next(path for path in cfg.cache_dir.iterdir() if path.name.endswith(".jsonl.gz") and "META" not in path.name)
        kept.write_bytes(content)
        with pytest.raises(MatchSourceError, match="damaged"):
            archive.matches(LEAGUE)

    def test_a_damaged_list_is_said(self, archive: BasketLabArchive, github: FakeArchive) -> None:
        github.files["archive.json"] = b"{half"
        with pytest.raises(MatchSourceError, match="damaged"):
            archive.competitions()


class TestGitHub:
    def test_it_is_read_with_the_session_of_the_user(self) -> None:
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"content", b"")) as run:
            assert read_from_github("a ~C2.gz", MatchesConfig(archive_repo="me/archive")) == b"content"
        command = run.call_args.args[0]
        assert command[:2] == ["gh", "api"] and command[-1] == "repos/me/archive/contents/a%20~C2.gz"

    @pytest.mark.parametrize(("failure", "said"), [
        (FileNotFoundError(), "gh"), (subprocess.TimeoutExpired("gh", 60), "60"),
        (subprocess.CompletedProcess([], 1, b"", b"HTTP 404: Not Found"), "404")])
    def test_what_goes_wrong_is_said(self, failure: object, said: str) -> None:
        with patch("subprocess.run", side_effect=[failure]), pytest.raises(OSError, match=said):
            read_from_github("x", MatchesConfig())


def _page(first: str = 'fill="#115798"', shorts: str = 'fill="#FFFFFF"', second: str = 'fill="#FFFFFF"') -> str:
    def path(name: str, attributes: str) -> str:
        return f'<path id="_ctl0_Main_{name}" d="M497.391 0H531" stroke="#000" {attributes}></path>'
    hidden = 'display="none" style="display: none;"'
    return "".join([path("camiseta_titular_principal", first), path("camiseta_titular_secundaria", hidden),
                    path("pantalon_titular_principal", shorts), path("camiseta_reserva_principal", second)])


class TestKits:
    def test_the_two_that_a_club_declares(self) -> None:
        assert parse_kits(_page()) == (Kit(shirt="#115798", shorts="#ffffff"), Kit(shirt="#ffffff", shorts=None))

    @pytest.mark.parametrize("page", ["", "<html>404</html>", _page(first='display="none"', second='fill="none"')])
    def test_none_declared(self, page: str) -> None:
        assert parse_kits(page) == (None, None)

    @pytest.mark.parametrize("failure", [OSError("down"), IncompleteRead(b"<html", 100)])  # the second is not an OSError
    def test_only_feb_has_them_and_a_page_that_fails_leaves_the_match_without_them(self, failure: Exception) -> None:
        match, asked = read_match(feb_document()), []

        def read(url: str) -> str:
            asked.append(url)
            if "22" in url:
                raise failure
            return _page()
        dressed = with_kits(match, "feb", MatchesConfig(), read=read)
        assert dressed.home.first_kit == Kit(shirt="#115798", shorts="#ffffff") and dressed.away.first_kit is None
        assert [url.rsplit("/", 1)[1] for url in asked] == ["11", "22"]
        assert with_kits(match, "fbcyl", MatchesConfig(), read=read) == match and len(asked) == 2


def _dressed(home: str | None, away: str | None, away_second: str | None = None):
    match = read_match(feb_document())
    def kit(shirt: str | None) -> Kit | None:
        return shirt and Kit(shirt=shirt, shorts=shirt) or None
    return match.model_copy(update={
        "home": match.home.model_copy(update={"first_kit": kit(home), "second_kit": kit("#00ff00")}),
        "away": match.away.model_copy(update={"first_kit": kit(away), "second_kit": kit(away_second)})})


def _seen(a: str, b: str) -> list[TeamKit]:
    return [TeamKit(team=Team.A, shirt=a, shorts=a), TeamKit(team=Team.B, shirt=b, shorts=b)]


class TestWhichTeamIsTheHomeClub:
    @pytest.mark.parametrize(("home", "away", "second", "expected"), [
        ("#ffffff", "#aa0000", None, Team.A), ("#aa0000", "#ffffff", None, Team.B),
        ("#aa0000", "#bb1010", "#ffffff", Team.B)])  # both in red: the visitors wear their second kit
    def test_by_what_they_wear(self, home: str, away: str, second: str | None, expected: Team) -> None:
        assert team_of_home(_seen("#c0b8b0", "#7a2a28"), _dressed(home, away, second)) is expected

    def test_it_is_not_said_without_knowing(self) -> None:
        assert team_of_home([], _dressed("#ffffff", "#aa0000")) is None
        assert team_of_home(_seen("#ffffff", "#aa0000"), _dressed("#ffffff", None)) is None
        assert team_of_home(_seen("#ffffff", "#aa0000"), _dressed(None, "#aa0000")) is None
        assert team_of_home(_seen("#ffffff", "#aa0000"), _dressed("#ffffff", "#ffffff")) is None  # either could be

    def test_a_tie_is_never_somebody_regression(self) -> None:
        """With no least difference asked for, a tie made the team B the home club."""
        same = _dressed("#ffffff", "#ffffff")
        assert team_of_home(_seen("#ffffff", "#aa0000"), same, MatchesConfig(min_difference=0.0)) is None
