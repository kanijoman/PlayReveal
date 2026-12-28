"""Uploading a video (POST /games): validation and cleanup (#101).

Symptom: ``notes.txt`` sent as ``application/octet-stream`` created a game that failed later with an
obscure error; an upload above the limit answered 500 on Windows (the partial file was unlinked while
still open) and left the game folder and a partial ``video.mp4`` behind.
Fix: the saved file must open as a video (else 422) and any failure removes the game folder after
closing the file (the size limit answers 413 with nothing left on disk).
"""

from __future__ import annotations

import errno
from pathlib import Path
from unittest.mock import patch

import pytest

from playreveal.config import Phase1Config, set_config

pytestmark = pytest.mark.unit

_FORM = {"name": "Upload test", "analyzed_team": "BOTH"}


def _tiny_video(path: Path, frames: int = 10) -> bytes:
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), (20 * i) % 256, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


def _upload(api, filename: str, content: bytes, content_type: str):
    return api.request(
        "POST", "/games", data=_FORM, files={"video": (filename, content, content_type)}
    )


def _game_dirs(output_dir: Path) -> list[Path]:
    return [p for p in output_dir.iterdir() if p.is_dir()]


class TestVideoValidation:
    def test_a_real_video_is_accepted(self, api, tmp_path) -> None:
        resp = _upload(api, "clip.avi", _tiny_video(tmp_path / "src.avi"), "video/x-msvideo")
        assert resp.status_code == 201, resp.text

    def test_a_text_file_sent_as_octet_stream_is_422_and_leaves_nothing(self, api, sample_config) -> None:
        resp = _upload(api, "notes.txt", b"just some notes, not a video" * 50, "application/octet-stream")
        assert resp.status_code == 422, resp.text
        assert "video" in resp.json()["detail"].lower()
        assert _game_dirs(sample_config.output_dir) == []
        assert api.request("GET", "/games").json() == []

    def test_a_video_extension_with_garbage_inside_is_422(self, api, sample_config) -> None:
        resp = _upload(api, "match.mp4", b"\x00\x01garbage" * 100, "video/mp4")
        assert resp.status_code == 422, resp.text
        assert _game_dirs(sample_config.output_dir) == []


class TestSizeLimit:
    def test_a_whole_match_fits_regression(self) -> None:
        """#211. Symptom: 413, once it had all been uploaded, for the recording of a match: 141 minutes are 10.8 GB."""
        two_hours_and_a_half = 10.8e9 / 141 * 150
        assert Phase1Config().max_upload_bytes > two_hours_and_a_half

    def test_an_oversize_upload_is_413_and_leaves_nothing_regression(self, api, sample_config, tmp_path) -> None:
        content = _tiny_video(tmp_path / "src.avi", frames=30)
        set_config(sample_config.model_copy(update={"max_upload_bytes": len(content) // 2}))
        resp = _upload(api, "clip.avi", content, "video/x-msvideo")
        assert resp.status_code == 413, resp.text
        assert _game_dirs(sample_config.output_dir) == []
        assert api.request("GET", "/games").json() == []

    def test_one_that_does_not_fit_in_the_disk_is_507_and_leaves_nothing_regression(self, api, sample_config) -> None:
        """#211. Symptom: an "Internal Server Error" that did not say why."""
        full = OSError(errno.ENOSPC, "No space left on device")
        with patch("playreveal.api.routers.games._copy_limited", side_effect=full):
            resp = _upload(api, "match.mp4", b"\x00" * 100, "video/mp4")
        assert resp.status_code == 507 and "No space left on device" in resp.json()["detail"]
        assert _game_dirs(sample_config.output_dir) == []


def test_create_game_does_not_block_the_event_loop() -> None:
    """The video is copied with blocking I/O, so the endpoint is a plain ``def`` (run in the threadpool)."""
    import inspect

    from playreveal.api.routers.games import create_game

    assert not inspect.iscoroutinefunction(create_game)
