"""A video that is already in the computer is analysed where it is: nobody copies 10 GB to have them twice (#223)."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.config import Phase1Config, get_config
from playreveal.ingestion.local_videos import local_videos

pytestmark = pytest.mark.unit


def _video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
    for shade in range(10):
        writer.write(np.full((48, 64, 3), shade * 20, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    return tmp_path / "Descargas"


@pytest.fixture()
def local_api(api, api_client, sample_config: Phase1Config, folder: Path):
    from playreveal.api.dependencies import config
    from playreveal.api.main import app

    app.dependency_overrides[config] = lambda: sample_config.model_copy(update={"video_dirs": (folder,)})
    yield api
    app.dependency_overrides.pop(config, None)


class TestTheList:
    def test_the_videos_of_the_folders_from_the_last_one(self, folder: Path) -> None:
        old, new = _video(folder / "Coruña - Valencia.mp4"), _video(folder / "liga" / "nuevo.MKV".lower())
        os.utime(old, (1, 1))
        (folder / "notas.txt").write_text("no", encoding="utf-8")
        found = local_videos([folder])
        assert [(one.name, one.path) for one in found] == [("nuevo.mkv", new.resolve()), ("Coruña - Valencia.mp4", old.resolve())]
        assert found[1].size_bytes == old.stat().st_size and found[1].modified.timestamp() == 1

    def test_no_further_down_than_one_folder(self, folder: Path) -> None:
        _video(folder / "a" / "b" / "deep.mp4")
        assert local_videos([folder]) == []

    def test_a_folder_that_is_not_there_or_is_given_twice(self, folder: Path, tmp_path: Path) -> None:
        _video(folder / "one.mp4")
        assert len(local_videos([folder, folder, tmp_path / "nope"])) == 1

    def test_a_download_that_has_not_ended_is_not_a_video(self, folder: Path) -> None:
        folder.mkdir()
        (folder / "half.mp4.crdownload").write_bytes(b"0")
        (folder / "empty.mp4").touch()
        assert local_videos([folder]) == []

    def test_the_folders_come_from_the_environment(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setattr("playreveal.config._default_config", None)
        monkeypatch.setenv("PLAYREVEAL_VIDEO_DIRS", os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")]))
        assert get_config().video_dirs == (tmp_path / "a", tmp_path / "b")
        monkeypatch.setattr("playreveal.config._default_config", None)


class TestAGameOfOne:
    def _create(self, api, path: Path):  # noqa: ANN202
        return api.request("POST", "/games/local", json={"name": "Norte - Sur", "path": str(path)})

    def test_it_is_listed_and_used_where_it_is(self, local_api, sample_config: Phase1Config, folder: Path) -> None:
        video = _video(folder / "match.mp4")
        listed = local_api.request("GET", "/videos").json()
        assert [(one["name"], one["path"], one["folder"]) for one in listed] == [("match.mp4", str(video.resolve()), folder.name)]
        made = self._create(local_api, video)
        assert made.status_code == 201
        game_id = made.json()["id"]
        assert Path(local_api.game(game_id).video_path) == video.resolve()
        assert list(sample_config.output_dir.rglob("*.mp4")) == [video]  # there is no copy
        told = local_api.request("GET", f"/games/{game_id}").json()
        assert (told["video_filename"], told["video_found"]) == ("match.mp4", True)

    def test_deleting_the_game_never_deletes_the_video(self, local_api, sample_config: Phase1Config, folder: Path) -> None:
        video = _video(folder / "match.mp4")
        game_id = self._create(local_api, video).json()["id"]
        results = sample_config.game_dir(game_id)
        results.mkdir(parents=True)
        assert local_api.request("DELETE", f"/games/{game_id}").status_code == 204
        assert video.is_file() and not results.exists()

    def test_only_those_that_are_listed(self, local_api, folder: Path, tmp_path: Path) -> None:
        _video(folder / "match.mp4")
        outside = _video(tmp_path / "secret" / "other.mp4")
        for path in (outside, folder / ".." / "secret" / "other.mp4", folder / "nope.mp4"):
            assert self._create(local_api, path).status_code == 404

    def test_one_that_cannot_be_read_makes_no_game(self, local_api, folder: Path) -> None:
        folder.mkdir()
        (folder / "bad.mp4").write_bytes(b"not a video")
        assert self._create(local_api, folder / "bad.mp4").status_code == 422
        assert (folder / "bad.mp4").is_file()
        assert local_api.request("GET", "/games").json() == []


class TestWatchingIt:
    def test_by_parts_as_a_player_asks(self, local_api, folder: Path) -> None:
        video = _video(folder / "Coruña.mp4")
        game_id = local_api.request("POST", "/games/local", json={"name": "x", "path": str(video)}).json()["id"]
        part = local_api.request("GET", f"/games/{game_id}/video", headers={"Range": "bytes=4-7"})
        assert (part.status_code, part.content) == (206, video.read_bytes()[4:8])
        assert part.headers["content-disposition"].startswith("inline")

    def test_one_that_was_moved_is_said_and_does_not_start(self, local_api, folder: Path) -> None:
        video = _video(folder / "match.mp4")
        game_id = local_api.request("POST", "/games/local", json={"name": "x", "path": str(video)}).json()["id"]
        video.unlink()
        assert local_api.request("GET", f"/games/{game_id}").json()["video_found"] is False
        for method, url in (("GET", "video"), ("POST", "analysis/start")):
            answer = local_api.request(method, f"/games/{game_id}/{url}")
            assert answer.status_code == 404 and "match.mp4" in answer.json()["detail"]
        assert local_api.game(game_id).status == "UPLOADED"
