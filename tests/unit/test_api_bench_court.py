"""API of the court annotation of the calibration bench (playreveal/api/routers/bench_court.py, #183).

The page asks which frames there are to annotate, shows each one's picture with the points saved, draws
the court the points define while they are placed and saves them in the clip's keypoints.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.config import Phase1Config, set_config
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation.bench import BenchClip, BenchManifest, ClipKind, save_manifest
from playreveal.evaluation.court_annotation import court_frame_path

pytestmark = pytest.mark.unit

_W, _H = 1280, 720
_SURE = ("c_bl", "c_tl", "m_bl", "m_br", "ft_l_b", "ft_l_t", "cc_b")


def _pixel(x_m: float, y_m: float) -> list[float]:
    court = np.float32([[0, 0], [COURT_LENGTH_M, 0], [COURT_LENGTH_M, COURT_WIDTH_M], [0, COURT_WIDTH_M]])
    image = np.float32([[60, 680], [1220, 680], [900, 200], [380, 200]])
    u, v = cv2.perspectiveTransform(np.float32([[[x_m, y_m]]]), cv2.getPerspectiveTransform(court, image))[0, 0]
    return [round(float(u), 1), round(float(v), 1)]


def _points(ids: tuple[str, ...] = _SURE) -> dict[str, list[float]]:
    by_id = {lm.id: lm for lm in COURT_LANDMARKS}
    return {k: _pixel(by_id[k].x_m, by_id[k].y_m) for k in ids}


@pytest.fixture()
def bench(api, sample_config: Phase1Config, tmp_path: Path) -> Phase1Config:
    """A bench with clip c1 (50 frames of 1280x720), frames 7 and 20 to annotate, the picture of 7 extracted."""
    cfg = sample_config.model_copy(update={
        "bench_dir": tmp_path / "bench", "bench_manifest_path": tmp_path / "manifest.json",
        "bench_court_frames_path": tmp_path / "court-frames.json",
    })
    clip = BenchClip(id="c1", game_id="g", file="c1.mp4", sha256="0" * 64, fps=30.0, frames=50, width=_W,
                     height=_H, kind=ClipKind.BROADCAST, source="s", rights="r")
    save_manifest(BenchManifest(clips=[clip]), cfg.bench_manifest_path)
    cfg.bench_court_frames_path.write_text(json.dumps({"c1": [20, 7]}), encoding="utf-8")
    picture = court_frame_path(cfg.bench_dir, "c1", 7)
    picture.parent.mkdir(parents=True)
    picture.write_bytes(cv2.imencode(".jpg", np.zeros((_H, _W, 3), dtype=np.uint8))[1].tobytes())
    set_config(cfg)
    return cfg


class TestTheFramesToAnnotate:
    def test_each_clip_lists_its_frames_with_the_points_saved_and_whether_the_picture_is_there(self, api, bench) -> None:
        assert api.request("PUT", "/bench/court/clips/c1/frames/20/points", json={"points": _points()}).status_code == 200
        (clip,) = api.request("GET", "/bench/court/clips").json()
        assert clip == {"clip_id": "c1", "width": _W, "height": _H, "frames": [
            {"frame": 7, "points": 0, "extracted": True}, {"frame": 20, "points": len(_SURE), "extracted": False}]}

    def test_without_a_list_there_is_nothing_to_annotate(self, api, bench) -> None:
        bench.bench_court_frames_path.unlink()
        assert api.request("GET", "/bench/court/clips").json() == []

    def test_a_list_that_does_not_fit_the_manifest_is_explained(self, api, bench) -> None:
        bench.bench_court_frames_path.write_text(json.dumps({"c1": [99]}), encoding="utf-8")
        response = api.request("GET", "/bench/court/clips")
        assert response.status_code == 422 and "99" in response.json()["detail"]


class TestThePicture:
    def test_an_extracted_frame_is_served_as_jpeg(self, api, bench) -> None:
        response = api.request("GET", "/bench/court/clips/c1/frames/7/image")
        assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"

    @pytest.mark.parametrize(("url", "mentions"), [
        ("/bench/court/clips/c1/frames/20/image", "bench.py court-frames"),  # listed, not extracted
        ("/bench/court/clips/c1/frames/8/image", "8"),  # not listed
        ("/bench/court/clips/zz/frames/7/image", "zz"),
    ])
    def test_what_is_not_there_is_a_404_that_says_why(self, api, bench, url: str, mentions: str) -> None:
        response = api.request("GET", url)
        assert response.status_code == 404 and mentions in response.json()["detail"]


class TestTheCourtDrawn:
    def test_the_points_draw_the_court(self, api, bench) -> None:
        body = api.request("POST", "/bench/court/clips/c1/overlay", json={"points": _points()}).json()
        assert body["status"] == "ok" and body["lines"] and body["deviating"] == []
        assert set(body["residuals"]) == set(_SURE) and body["check"] == "agree"

    def test_a_point_on_another_sports_line_is_named(self, api, bench) -> None:
        points = _points() | {"m_bl": _pixel(14.0, 3.0)}  # the crossing with the volleyball touchline
        body = api.request("POST", "/bench/court/clips/c1/overlay", json={"points": points}).json()
        assert body["deviating"] == ["m_bl"]

    def test_points_the_others_cannot_place_are_listed(self, api, bench) -> None:
        """The jump ball: they agree, but only cc_t is placed by the others (#185)."""
        points = _points(("ft_l_t", "ft_r_t", "cc_b", "cc_t", "m_bl"))
        body = api.request("POST", "/bench/court/clips/c1/overlay", json={"points": points}).json()
        assert body["check"] == "agree" and body["unchecked"] == ["cc_b", "ft_l_t", "ft_r_t", "m_bl"]

    def test_too_few_points_draw_nothing(self, api, bench) -> None:
        body = api.request("POST", "/bench/court/clips/c1/overlay", json={"points": _points(_SURE[:3])}).json()
        assert body == {"status": "too_few", "lines": [], "residuals": {}, "deviating": [], "check": None,
                        "unchecked": []}

    def test_an_unknown_point_is_a_422_that_names_it(self, api, bench) -> None:
        response = api.request("POST", "/bench/court/clips/c1/overlay", json={"points": {"zz": [1, 2]}})
        assert response.status_code == 422 and "zz" in response.json()["detail"]


class TestSavingAFrame:
    def test_the_points_saved_come_back_and_none_remove_the_frame(self, api, bench) -> None:
        url = "/bench/court/clips/c1/frames/7/points"
        assert api.request("GET", url).json() == {"points": {}}
        saved = api.request("PUT", url, json={"points": _points()}).json()
        assert saved == {"points": _points()} and api.request("GET", url).json() == saved
        keypoints = json.loads((bench.bench_dir / "annotations" / "c1" / "keypoints.json").read_text(encoding="utf-8"))
        assert set(keypoints) == {"7"}
        assert api.request("PUT", url, json={"points": {}}).json() == {"points": {}}
        assert api.request("GET", url).json() == {"points": {}}

    def test_points_that_cannot_be_checked_are_saved_too(self, api, bench) -> None:
        response = api.request("PUT", "/bench/court/clips/c1/frames/7/points", json={"points": _points(_SURE[:3])})
        assert response.status_code == 200 and response.json() == {"points": _points(_SURE[:3])}

    def test_an_unknown_point_is_a_422_that_names_it_and_nothing_is_saved(self, api, bench) -> None:
        response = api.request("PUT", "/bench/court/clips/c1/frames/7/points", json={"points": {"zz": [1, 2]}})
        assert response.status_code == 422 and "zz" in response.json()["detail"]
        assert not (bench.bench_dir / "annotations").exists()

    def test_a_frame_not_listed_cannot_be_saved(self, api, bench) -> None:
        response = api.request("PUT", "/bench/court/clips/c1/frames/8/points", json={"points": _points()})
        assert response.status_code == 404 and "court-frames.json" in response.json()["detail"]
        assert not (bench.bench_dir / "annotations").exists()

    @pytest.mark.parametrize(("method", "url"), [("PUT", "/bench/court/clips/c1/frames/7/points"),
                                                 ("POST", "/bench/court/clips/c1/overlay")])
    def test_a_coordinate_that_is_not_finite_is_a_422_and_nothing_is_saved_regression(
            self, api, bench, method: str, url: str) -> None:
        """1e309 reads as infinity: it was saved as `Infinity`, which is not JSON (review of PR #190)."""
        response = api.request(method, url, content=b'{"points": {"c_bl": [1e309, 2]}}',
                               headers={"content-type": "application/json"})
        assert response.status_code == 422 and "c_bl" in response.json()["detail"]
        assert not (bench.bench_dir / "annotations").exists()
