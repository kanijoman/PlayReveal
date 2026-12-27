"""The lists of the report leave the API a page at a time (#118)."""

from __future__ import annotations

from pathlib import Path

import pytest

from playreveal.export.track_exporter import TrackExporter
from playreveal.metrics.summary import summarise
from tests.unit.test_timeline_summary import _close, _seen, _timeline

pytestmark = pytest.mark.unit


@pytest.fixture()
def analysed(api, tmp_path: Path) -> str:
    """A game whose analysis has seen 120 people, each close to the next one."""
    records = [record for track in range(120) for record in _seen(track, range(track, track + 2), 1.5)]
    pairs = [pair for track in range(119) for pair in _close(track, track + 1, range(track + 1, track + 2), 2.5)]
    path = TrackExporter(output_dir=tmp_path / "analysis").export_json(_timeline(records, pairs))
    return str(api.make_game("DONE", timeline_path=str(path)))


class TestPages:
    def test_the_tracks(self, api, analysed: str) -> None:
        page = api.request("GET", f"/games/{analysed}/analysis/tracks").json()
        assert page["total"] == 120 and [row["track_id"] for row in page["items"]] == list(range(50))
        assert page["items"][1] == {"track_id": 1, "detection_class": "PLAYER", "first_timestamp_ms": 40.0, "frame_count": 2,
                                    "avg_velocity_ms": 1.5}

    def test_the_proximity(self, api, analysed: str) -> None:
        page = api.request("GET", f"/games/{analysed}/analysis/proximity", params={"offset": 100, "limit": 10}).json()
        assert page["total"] == 119 and [row["track_id_a"] for row in page["items"]] == list(range(100, 110))
        assert page["items"][0] == {"track_id_a": 100, "track_id_b": 101, "start_ms": 4040.0, "end_ms": 4040.0,
                                    "min_distance_m": 2.5}

    @pytest.mark.parametrize(("offset", "rows"), [(110, 10), (120, 0), (500, 0)])
    def test_there_may_be_no_more(self, api, analysed: str, offset: int, rows: int) -> None:
        page = api.request("GET", f"/games/{analysed}/analysis/tracks", params={"offset": offset}).json()
        assert (page["total"], len(page["items"])) == (120, rows)

    @pytest.mark.parametrize("params", [{"limit": 201}, {"limit": 0}, {"offset": -1}])
    def test_nobody_gets_them_all_at_once(self, api, analysed: str, params: dict[str, int]) -> None:
        assert api.request("GET", f"/games/{analysed}/analysis/tracks", params=params).status_code == 422


@pytest.mark.parametrize("which", ["tracks", "proximity"])
class TestNothingToList:
    def test_a_game_that_is_not_there(self, api, which: str) -> None:
        assert api.request("GET", f"/games/none/analysis/{which}").status_code == 404

    def test_a_game_not_analysed(self, api, which: str) -> None:
        assert api.request("GET", f"/games/{api.make_game('READY')}/analysis/{which}").status_code == 404

    def test_an_analysis_whose_file_is_gone(self, api, tmp_path: Path, which: str) -> None:
        game = api.make_game("DONE", timeline_path=str(tmp_path / "gone" / "timeline.json"))
        assert api.request("GET", f"/games/{game}/analysis/{which}").status_code == 404


class TestAFileCutShort:
    """As a power cut may leave it: the page says that it cannot be read, not that the server failed."""

    @staticmethod
    def _answer(api, game: str, path: Path) -> tuple[int, str]:
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
        answer = api.request("GET", f"/games/{game}/analysis/tracks")
        return answer.status_code, answer.json()["detail"]

    def test_the_timeline(self, api, analysed: str, tmp_path: Path) -> None:
        status, detail = self._answer(api, analysed, tmp_path / "analysis" / "timeline.json")
        assert status == 409 and "cannot be read" in detail

    def test_the_summary(self, api, analysed: str, tmp_path: Path) -> None:
        summary = summarise(_timeline(_seen(1, range(50), 1.5)), 0.5)
        status, detail = self._answer(api, analysed, TrackExporter(tmp_path / "analysis").export_summary(summary))
        assert status == 409 and "cannot be read" in detail
