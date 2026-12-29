"""Who plays in each team, who referees and who is not in play (#22, #70, #219), from how they look and where they stand."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from playreveal.config import TeamsConfig
from playreveal.court.coordinates import VideoCourt
from playreveal.detection.models import DetectionClass
from playreveal.identification.models import Looks, Team
from playreveal.identification.teams import who_is_who
from playreveal.tables import IDENTIFIED
from tests.tables import followed, rows

pytestmark = pytest.mark.unit

_PLAYER, _REFEREE, _OTHER = DetectionClass.PLAYER, DetectionClass.REFEREE, DetectionClass.OTHER
_EVERY = 10  # frames from a look to the next
_WHITE, _RED, _PINK, _GREY = (92.0, 0, 0, 90, 0, 0), (45.0, 60, 35, 44, 58, 33), (60.0, 60, -20, 10, 0, 0), (50.0, 0, 0, 30, 0, 0)
_DRESS = {"white": (_WHITE, (1.0, 0.0, 0.0)), "red": (_RED, (-1.0, 0.0, 0.0)), "referee": (_PINK, (0.0, 1.0, 0.0)),
          "coach": (_GREY, (0.0, -1.0, 0.0))}
_LOOKS_LIKE = {"white": 0, "red": 0, "referee": 1, "coach": 2}  # a player, a referee, somebody else


class Match:
    """People who are followed over a court whose pixels are its centimetres, and how each looks every ten frames."""

    def __init__(self, frames: int = 200) -> None:
        self._frames, self._rows, self._looks, self._rng = frames, [], [], np.random.default_rng(0)

    def someone(
        self, track: int, dress: str | Sequence[str], place: tuple[float, float], *, frames: range | None = None,
        hidden: float = 0.0, looked: bool = True, sure: float = 0.97,
    ) -> Match:
        """*dress*: what they wear, or what is seen of them in each look, when it changes. *place*, on the court (m)."""
        x, y = 100 * place[0], 100 * place[1]
        for frame in frames or range(self._frames):
            look = frame % _EVERY == 0 and looked
            if look:
                self._see(dress if isinstance(dress, str) else dress[min(frame // _EVERY, len(dress) - 1)], hidden, sure)
            self._rows.append({"track_id": track, "frame_idx": frame, "box": (x - 30, y - 120, x + 30, y),
                               "look": len(self._looks) - 1 if look else None})
        return self

    def _see(self, wears: str, hidden: float, sure: float) -> None:
        colours, style = _DRESS[wears]
        roles = np.full(3, (1 - sure) / 2)
        roles[_LOOKS_LIKE[wears]] = sure
        self._looks.append((np.log(roles), np.array(style) + self._rng.normal(0, 0.1, 3), np.array(colours, float), hidden))

    def teams_on_court(self, each: int = 5) -> Match:
        """So many of each, standing at their places."""
        for n in range(each):
            self.someone(1 + n, "white", (4.0 + 4 * n, 4.0)).someone(11 + n, "red", (5.0 + 4 * n, 9.0))
        return self

    @property
    def tracks(self) -> pl.DataFrame:
        return followed(self._rows)

    @property
    def looks(self) -> Looks:
        roles, style, colours, hidden = (np.array(kind) for kind in zip(*self._looks, strict=True))
        return Looks(roles, style, colours, hidden)

    def told(self, court: VideoCourt | None = None, cfg: TeamsConfig | None = None):  # noqa: ANN201
        seen = court or VideoCourt(np.arange(self._frames), lambda _, pixels: pixels / 100)
        return who_is_who(self.tracks, self.looks, seen, cfg or TeamsConfig())


def _what(told: pl.DataFrame) -> dict[int, set[tuple[str, str | None]]]:
    """What each track is, and of which team."""
    out: dict[int, set[tuple[str, str | None]]] = {}
    for row in told.iter_rows(named=True):
        out.setdefault(row["track_id"], set()).add((row["detection_class"], row["team"]))
    return out


def test_the_two_teams_come_from_the_match_itself() -> None:
    told = Match().teams_on_court().someone(21, "referee", (14.0, 1.0)).told()
    assert told.tracks.schema == IDENTIFIED
    what = _what(told.tracks)
    assert all(what[n] == {(_PLAYER, Team.A)} and what[10 + n] == {(_PLAYER, Team.B)} for n in range(1, 6))
    assert what[21] == {(_REFEREE, None)}


def test_the_first_team_is_the_one_with_the_lighter_shirt_and_both_have_their_colours() -> None:
    first, second = Match().teams_on_court().told().teams
    assert (first.team, second.team) == (Team.A, Team.B)
    red, green, blue = (int(second.shirt[n:n + 2], 16) for n in (1, 3, 5))
    assert first.shirt == "#e8e8e8" and red > 2 * max(green, blue)  # the grey of a lightness of 92


def test_the_colour_of_a_shirt_is_that_of_those_in_whom_it_shows() -> None:
    """In most looks there is some floor or shade in it, which turns any colour greyish."""
    match = Match().teams_on_court()
    looks = match.looks
    dull = np.arange(len(looks.colours)) % 2 == 0
    looks.colours[dull] *= (1, 0.3, 0.3, 1, 0.3, 0.3)
    told = who_is_who(match.tracks, looks, VideoCourt(), TeamsConfig())
    assert told.teams[1].shirt == Match().teams_on_court().told().teams[1].shirt


def test_a_black_shirt_does_not_take_the_colour_of_the_floor() -> None:
    """Symptom: that of domusa-caceres-1 was shown brown. In a shirt without a colour, the most vivid is what is not shirt."""
    match = Match().teams_on_court()
    looks = match.looks
    red = looks.colours[:, 1] > 30
    looks.colours[red] = (20, 0, 0, 20, 0, 0)
    looks.colours[np.flatnonzero(red)[::2]] = (40, 3, 9, 50, 5, 15)  # with some floor in it
    dark = who_is_who(match.tracks, looks, VideoCourt(), TeamsConfig()).teams[1].shirt
    red_, green, blue = (int(dark[n:n + 2], 16) for n in (1, 3, 5))
    assert max(red_, green, blue) - min(red_, green, blue) < 14


def test_a_number_that_goes_from_a_player_to_a_rival_is_cut_where_it_does() -> None:
    """Trackers do it when two players cross: a single team for the whole track would give the plays of one to the other."""
    told = Match().teams_on_court(4).someone(30, ["white"] * 8 + ["red"] * 12, (20.0, 7.0)).told().tracks
    first, second = (told.filter(pl.col("track_id") == n) for n in (30, 31))
    assert set(first["team"]) == {Team.A} and set(second["team"]) == {Team.B}
    assert first["frame_idx"].to_list() == list(range(0, 75)) and second["frame_idx"].to_list() == list(range(75, 200))


def test_a_look_at_whoever_covers_someone_changes_nothing() -> None:
    match = Match().teams_on_court(4)
    match.someone(30, "white", (20.0, 7.0), frames=range(0, 100)).someone(30, "red", (20.0, 7.0), frames=range(100, 101), hidden=0.9)
    match.someone(30, "white", (20.0, 7.0), frames=range(101, 200))
    assert _what(match.told().tracks)[30] == {(_PLAYER, Team.A)}


def test_whoever_is_seen_outside_dressed_like_nobody_is_not_in_play() -> None:
    told = Match().teams_on_court().someone(40, "coach", (10.0, 16.5)).told()
    assert _what(told.tracks)[40] == {(_OTHER, None)}


def test_a_player_who_takes_a_throw_in_is_still_a_player() -> None:
    told = Match().teams_on_court(4).someone(30, "red", (10.0, 15.6), sure=0.9).told()
    assert _what(told.tracks)[30] == {(_PLAYER, Team.B)}


def test_a_team_has_no_more_than_five_on_the_court() -> None:
    """The substitute on the edge of the bench, dressed like the rest: being one too many at every moment tells on them."""
    match = Match().teams_on_court().someone(30, "white", (10.0, 15.8), sure=0.9)
    assert _what(match.told().tracks)[30] != {(_PLAYER, Team.A)}
    free = TeamsConfig(too_many_cost=0.0)
    assert _what(match.told(cfg=free).tracks)[30] == {(_PLAYER, Team.A)}


def test_there_are_no_more_than_three_referees() -> None:
    match = Match().teams_on_court()
    for n in range(3):
        match.someone(21 + n, "referee", (6.0 + 6 * n, 1.0))
    match.someone(24, "referee", (10.0, 15.8), sure=0.6)  # someone at the table with a shirt like theirs
    what = _what(match.told().tracks)
    assert all(what[21 + n] == {(_REFEREE, None)} for n in range(3)) and what[24] != {(_REFEREE, None)}


def test_without_a_court_it_is_told_by_how_they_look() -> None:
    told = Match().teams_on_court().someone(40, "coach", (10.0, 16.5)).someone(21, "referee", (14.0, 1.0)).told(VideoCourt())
    what = _what(told.tracks)
    assert what[1] == {(_PLAYER, Team.A)} and what[11] == {(_PLAYER, Team.B)}
    assert what[40] == {(_OTHER, None)} and what[21] == {(_REFEREE, None)}


@pytest.mark.parametrize("match", [
    pytest.param(Match(20).someone(1, "white", (4.0, 4.0)).someone(2, "red", (9.0, 4.0)), id="too few looks to know"),
    pytest.param(Match(600).someone(1, "white", (4.0, 4.0)).someone(2, "white", (9.0, 4.0)).someone(
        3, "red", (12.0, 4.0), frames=range(30)), id="one team, and somebody who goes by"),
])
def test_without_two_teams_to_tell_apart_nobody_has_one(match: Match) -> None:
    told = match.told()
    assert told.teams == [] and told.tracks["team"].null_count() == len(told.tracks) and set(told.tracks["detection_class"]) == {_PLAYER}


def test_whoever_was_never_looked_at_is_a_player_of_an_unknown_team() -> None:
    told = Match().teams_on_court().someone(50, "white", (20.0, 7.0), frames=range(3, 9), looked=False).told()
    assert _what(told.tracks)[50] == {(_PLAYER, None)}


def test_the_ball_and_the_rest_of_the_table_stay_as_they_were() -> None:
    match = Match().teams_on_court()
    ball = followed([{"track_id": -1, "frame_idx": n, "detection_class": DetectionClass.BALL, "box": (0, 0, 9, 9)} for n in range(200)])
    tracks = pl.concat([match.tracks, ball]).sort("frame_idx", maintain_order=True)
    told = who_is_who(tracks, match.looks, VideoCourt(), TeamsConfig()).tracks
    same = ["frame_idx", "timestamp_ms", "track_id", "confidence", "x_min", "y_max"]
    assert told.select(same).equals(tracks.select(same))
    assert set(told.filter(pl.col("track_id") == -1)["detection_class"]) == {DetectionClass.BALL}


def test_the_same_match_is_told_the_same_way() -> None:
    match = Match().teams_on_court(4).someone(30, ["white"] * 8 + ["red"] * 12, (20.0, 7.0))
    assert match.told().tracks.equals(match.told().tracks)


def test_nobody_was_seen_or_looked_at() -> None:
    nothing = Looks(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 6)), np.empty(0))
    told = who_is_who(followed([]), nothing, VideoCourt(), TeamsConfig())
    assert told.tracks.schema == IDENTIFIED and told.tracks.is_empty() and told.teams == []
    unseen = who_is_who(followed([{"track_id": 1, "frame_idx": 0}]), None, VideoCourt(), TeamsConfig())
    assert [(row.detection_class, row.team) for row in rows(unseen.tracks)] == [(_PLAYER, None)] and unseen.teams == []


def test_the_pictures_that_show_a_team_are_of_its_players_well_seen() -> None:
    match = Match().teams_on_court(4).someone(30, "white", (20.0, 7.0), hidden=0.4)
    shown = match.told(cfg=TeamsConfig(pictures=4)).shown
    assert shown.group_by("team").len().sort("team").rows() == [(Team.A, 4), (Team.B, 4)]
    assert 30 not in shown["track_id"].to_list()
    assert shown.filter(team=Team.A)["frame_idx"].n_unique() == 4  # from all along the match
