"""The two teams of a game (#219): the analysis tells them apart, and whoever reads the report may say which one is which."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import polars as pl
import pytest

from playreveal.export.team_pictures import team_pictures, write_team_pictures
from playreveal.export.track_exporter import TrackExporter
from playreveal.identification.models import Team, TeamKit
from playreveal.ingestion.video_reader import VideoReader
from playreveal.metrics.summary import summarise
from playreveal.tables import BOX
from tests.tables import rec, timeline

pytestmark = pytest.mark.unit

_KITS = [TeamKit(team=Team.A, shirt="#f0f0f0", shorts="#101010"), TeamKit(team=Team.B, shirt="#c02020", shorts="#c02020")]


_SCHEMA = pl.Schema({"team": pl.Enum(Team), "track_id": pl.Int32(), "frame_idx": pl.Int32(), **dict.fromkeys(BOX, pl.Float32())})


def _video(folder: Path) -> VideoReader:
    """Two seconds at 50 frames a second, of which one of two is analysed: each frame is as light as its number."""
    writer = cv2.VideoWriter(str(folder / "v.avi"), cv2.VideoWriter.fourcc(*"MJPG"), 50.0, (320, 240))
    for number in range(100):
        writer.write(np.full((240, 320, 3), 2 * number, np.uint8))
    writer.release()
    return VideoReader(folder / "v.avi", target_fps=25.0)


def _shown(*rows: tuple[str, int]) -> pl.DataFrame:
    return pl.DataFrame([{"team": team, "track_id": 1, "frame_idx": frame, "x_min": 10.0, "y_min": 20.0, "x_max": 59.0, "y_max": 139.0}
                         for team, frame in rows], schema=_SCHEMA)


def _analysed(api, kits: list[TeamKit]) -> str:
    game_id = api.make_game("DONE")
    folder = api._output_dir / game_id
    seen = timeline([rec(1, 0, team=Team.A), rec(2, 0)], teams=kits)
    api.update(game_id, timeline_path=str(TrackExporter(folder).export_timeline(seen)))
    TrackExporter(folder).export_summary(summarise(seen, 0.5))
    write_team_pictures(_video(folder), _shown(("A", 3), ("A", 20), ("B", 20)), folder)
    return game_id


class TestPictures:
    def test_they_are_cut_from_the_frames_that_were_analysed(self, tmp_path: Path) -> None:
        write_team_pictures(_video(tmp_path), _shown(("A", 3), ("A", 20), ("B", 20)), tmp_path)
        first, second = team_pictures(tmp_path, Team.A)
        assert [path.name for path in (first, second, *team_pictures(tmp_path, Team.B))] == ["A-1.jpg", "A-2.jpg", "B-1.jpg"]
        assert cv2.imread(str(first)).shape == (120, 50, 3)
        assert [cv2.imread(str(path)).mean() for path in (first, second)] == pytest.approx([12, 80], abs=3)  # the 6th and the 40th

    def test_those_of_the_analysis_before_go(self, tmp_path: Path) -> None:
        video = _video(tmp_path)
        write_team_pictures(video, _shown(("A", 3), ("B", 20)), tmp_path)
        write_team_pictures(video, _shown(), tmp_path)
        assert team_pictures(tmp_path, Team.A) == team_pictures(tmp_path, Team.B) == []


class TestTheTeamsOfAGame:
    def test_what_they_wear_and_who_plays_in_them(self, api) -> None:
        game_id = _analysed(api, _KITS)
        first, second = api.request("GET", f"/games/{game_id}/teams").json()
        assert (first["team"], first["name"], first["shirt"], first["shorts"]) == ("A", None, "#f0f0f0", "#101010")
        assert [url.partition("?")[0] for url in first["picture_urls"]] == [f"/media/{game_id}/teams/A-{n}.jpg" for n in (1, 2)]
        assert second["team"] == "B" and len(second["picture_urls"]) == 1
        tracks = api.request("GET", f"/games/{game_id}/analysis/tracks").json()["items"]
        assert [(track["track_id"], track["team"]) for track in tracks] == [(1, "A"), (2, None)]

    def test_naming_them_repeats_nothing(self, api) -> None:
        game_id = _analysed(api, _KITS)
        named = api.request("PUT", f"/games/{game_id}/teams", json={"a": " Zamora ", "b": ""})
        assert named.status_code == 200 and [team["name"] for team in named.json()] == ["Zamora", None]
        assert named.json() == api.request("GET", f"/games/{game_id}/teams").json()
        game = api.game(game_id)
        assert (game.status, game.team_a_name, game.team_b_name) == ("DONE", "Zamora", None)

    def test_if_they_could_not_be_told_apart_there_are_none(self, api) -> None:
        assert api.request("GET", f"/games/{_analysed(api, [])}/teams").json() == []

    @pytest.mark.parametrize("method", ["GET", "PUT"])
    def test_before_the_analysis_there_are_none_to_name(self, api, method: str) -> None:
        body = {"json": {"a": "x"}} if method == "PUT" else {}
        assert api.request(method, f"/games/{api.make_game()}/teams", **body).status_code == 404
        assert api.request(method, "/games/nope/teams", **body).status_code == 404

    def test_a_name_that_does_not_fit_is_refused(self, api) -> None:
        assert api.request("PUT", f"/games/{_analysed(api, _KITS)}/teams", json={"a": "x" * 256}).status_code == 422
