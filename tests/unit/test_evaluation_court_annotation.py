"""Unit tests for the court annotation of the calibration bench (playreveal/evaluation/court_annotation.py, #183)."""

from __future__ import annotations

import contextlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M
from playreveal.evaluation import court_annotation
from playreveal.evaluation.annotations import (
    AnnotatedBox,
    ClipAnnotation,
    Segment,
    SegmentKind,
    TrackClass,
    load_annotation,
    save_annotation,
)
from playreveal.evaluation.bench import BenchClip, ClipKind
from playreveal.evaluation.court_annotation import (
    court_frame_path,
    court_overlay,
    extract_court_frames,
    frame_points,
    load_court_frames,
    project_court_lines,
    save_court_frame,
)

pytestmark = pytest.mark.unit

_W, _H = 1280, 720
_STEP = 0.1
_DEVIATION = 20.0


def _court_to_image() -> np.ndarray:
    court = np.float32([[0, 0], [COURT_LENGTH_M, 0], [COURT_LENGTH_M, COURT_WIDTH_M], [0, COURT_WIDTH_M]])
    image = np.float32([[60, 680], [1220, 680], [900, 200], [380, 200]])
    return cv2.getPerspectiveTransform(court, image).astype(np.float64)


def _pixel(x_m: float, y_m: float) -> tuple[float, float]:
    u, v = cv2.perspectiveTransform(np.float32([[[x_m, y_m]]]), _court_to_image())[0, 0]
    return float(u), float(v)


def _truth() -> dict[str, tuple[float, float]]:
    return {lm.id: _pixel(lm.x_m, lm.y_m) for lm in COURT_LANDMARKS}


_SURE = ("c_bl", "c_tl", "m_bl", "m_br", "ft_l_b", "ft_l_t", "cc_b")


def _clip(clip_id: str = "c1", frames: int = 50) -> BenchClip:
    return BenchClip(id=clip_id, game_id="g", file=f"{clip_id}.mp4", sha256="0" * 64, fps=30.0, frames=frames,
                     width=_W, height=_H, kind=ClipKind.BROADCAST, source="s", rights="r")


class TestLoadCourtFrames:
    def test_the_frames_of_each_clip_come_back_sorted(self, tmp_path: Path) -> None:
        path = tmp_path / "court-frames.json"
        path.write_text(json.dumps({"c1": [30, 5, 12]}), encoding="utf-8")
        assert load_court_frames(path, {"c1": _clip()}) == {"c1": [5, 12, 30]}

    def test_no_file_means_nothing_to_annotate(self, tmp_path: Path) -> None:
        assert load_court_frames(tmp_path / "court-frames.json", {"c1": _clip()}) == {}

    @pytest.mark.parametrize(("content", "mentions"), [
        ({"zz": [1]}, ("zz",)),
        ({"c1": [0]}, ("c1", "0")),
        ({"c1": [51]}, ("c1", "51")),
        ({"c1": [3, 3]}, ("c1", "3")),
        ({"c1": "7"}, ("c1",)),
    ])
    def test_what_does_not_fit_the_manifest_is_rejected_by_name(
        self, tmp_path: Path, content: object, mentions: tuple[str, ...]
    ) -> None:
        path = tmp_path / "court-frames.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(ValueError) as err:
            load_court_frames(path, {"c1": _clip()})
        assert all(m in str(err.value) for m in mentions)


class TestCourtOverlay:
    def test_exact_points_draw_the_court_through_every_landmark(self) -> None:
        truth = _truth()
        overlay = court_overlay({k: truth[k] for k in _SURE}, width=_W, height=_H, step_m=_STEP,
                                deviation_px=_DEVIATION)
        assert overlay.status == "ok" and overlay.deviating == []
        assert max(overlay.residuals.values()) < 0.5 and set(overlay.residuals) == set(_SURE)
        drawn = np.vstack([np.asarray(line) for line in overlay.lines])
        for landmark in ("c_br", "ft_r_t", "3p_r_c"):  # never placed: the drawing still passes there
            assert np.min(np.linalg.norm(drawn - truth[landmark], axis=1)) < 3

    def test_a_point_on_another_sports_line_deviates_and_the_court_follows_the_others(self) -> None:
        """The near half-court point on the volleyball touchline, 3 m inside the court (claret-tgn-1)."""
        truth = _truth()
        placed = {k: truth[k] for k in _SURE}
        placed["m_bl"] = _pixel(14.0, 3.0)
        overlay = court_overlay(placed, width=_W, height=_H, step_m=_STEP, deviation_px=_DEVIATION)
        assert overlay.status == "ok" and overlay.deviating == ["m_bl"]
        assert overlay.residuals["m_bl"] > 100
        assert max(r for k, r in overlay.residuals.items() if k != "m_bl") < 0.5
        drawn = np.vstack([np.asarray(line) for line in overlay.lines])
        assert np.min(np.linalg.norm(drawn - truth["m_bl"], axis=1)) < 3  # the touchline, where m_bl belongs

    def test_how_far_the_points_could_be_checked_is_said(self) -> None:
        """agree: every point within the threshold of the court drawn; exact: 4 points, the court passes
        through all of them whatever they are; unclear: one disagrees and too few remain to tell which."""
        truth = _truth()

        def check(points: dict[str, tuple[float, float]]) -> str | None:
            return court_overlay(points, width=_W, height=_H, step_m=_STEP, deviation_px=_DEVIATION).check

        assert check({k: truth[k] for k in _SURE}) == "agree"
        assert check({k: truth[k] for k in ("c_bl", "c_tl", "c_br", "c_tr")}) == "exact"
        corners_and_centre = {k: truth[k] for k in ("c_bl", "c_tl", "c_br", "c_tr", "m_c")}
        corners_and_centre["m_c"] = (truth["m_c"][0] + 100, truth["m_c"][1])
        assert check(corners_and_centre) == "unclear"
        assert check({k: truth[k] for k in _SURE} | {"m_bl": _pixel(14.0, 3.0)}) == "deviating"
        assert check({k: truth[k] for k in _SURE[:3]}) is None  # nothing drawn, nothing checked

    def test_five_points_no_four_of_which_place_the_fifth_are_not_said_to_agree_regression(self) -> None:
        """Regression (#185): claret-tgn-1 frame 1040 was «every point agrees» with the court drawn off
        the painted lines. No four of its five points put the fifth within the threshold (nothing could
        be told), and the check fell back to the residuals of the fit of all five, small with 2 degrees
        of freedom left."""
        claret_1040 = {"ln_l_bb": (206.0, 1111.0), "3p_l_c": (1773.0, 1083.0), "ft_l_t": (1486.0, 969.0),
                       "ft_l_c": (1308.0, 1074.0), "c_tl": (1020.0, 832.0)}
        overlay = court_overlay(claret_1040, width=2548, height=1394, step_m=_STEP, deviation_px=_DEVIATION)
        assert overlay.status == "ok" and overlay.deviating == [] and overlay.check == "unclear"

    def test_points_the_others_cannot_place_are_named_unchecked(self) -> None:
        """The jump ball (coruna-valencia-1 115): the centre circle, the free-throw ends and the half-court
        crossing. They agree, but only cc_t is placed by the others (#185)."""
        truth = _truth()
        overlay = court_overlay({k: truth[k] for k in ("ft_l_t", "ft_r_t", "cc_b", "cc_t", "m_bl")},
                                width=_W, height=_H, step_m=_STEP, deviation_px=_DEVIATION, click_noise_px=3.0)
        assert overlay.check == "agree" and overlay.unchecked == ["cc_b", "ft_l_t", "ft_r_t", "m_bl"]

    @pytest.mark.parametrize(("ids", "status"), [
        ((), "too_few"),
        (("c_bl", "c_tl", "m_bl"), "too_few"),
        (("m_bl", "cc_b", "cc_t", "c_bl"), "degenerate"),  # three of them on the halfway line
    ])
    def test_points_that_do_not_fix_the_court_draw_nothing(self, ids: tuple[str, ...], status: str) -> None:
        truth = _truth()
        overlay = court_overlay({k: truth[k] for k in ids}, width=_W, height=_H, step_m=_STEP,
                                deviation_px=_DEVIATION)
        assert overlay.status == status and overlay.lines == [] and overlay.residuals == {}

    def test_an_unknown_point_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="zz"):
            court_overlay({"zz": (1.0, 2.0)}, width=_W, height=_H, step_m=_STEP, deviation_px=_DEVIATION)

    def test_four_points_on_the_halfway_line_and_one_more_fix_no_court_regression(self) -> None:
        """casablanca-manresa-1 frame 99 (jump ball): the clicks are not exactly on one line in the
        image, so the fit had rank 8 and drew a court through them with residuals of 1500 px."""
        frame_99 = {"m_br": (1335.5, 532.5), "m_c": (1214.1, 911.2), "cc_b": (1166.1, 1057.3),
                    "cc_t": (1248.7, 792.5), "3p_r_c": (2545.4, 953.9)}
        overlay = court_overlay(frame_99, width=2552, height=1392, step_m=_STEP, deviation_px=_DEVIATION)
        assert overlay.status == "degenerate" and overlay.lines == [] and overlay.residuals == {}


class TestProjectCourtLines:
    def test_lines_behind_the_camera_are_cut_not_wrapped(self) -> None:
        """Depth 1 - x / 10: the court beyond x = 10 m is behind the camera and must not be drawn."""
        homography = np.array([[50.0, 0, 100], [0, 30.0, 100], [-0.1, 0, 1.0]])
        lines = project_court_lines(homography, width=_W, height=_H, step_m=_STEP)
        assert lines
        for line in lines:
            court = np.asarray(line)
            assert court.shape[1] == 2 and len(court) >= 2
        drawn_x = [x for line in lines for x, _ in line]
        assert max(drawn_x) < 1.5 * _W + _W / 2 and min(drawn_x) > _W / 2 - 1.5 * _W

    def test_the_whole_court_in_view_is_drawn_in_one_piece_per_line(self) -> None:
        lines = project_court_lines(_court_to_image(), width=_W, height=_H, step_m=_STEP)
        assert len(lines) == 20  # 2 sidelines, 2 baselines, halfway, centre circle, 7 per end
        assert all(0 <= x <= _W and 0 <= y <= _H for line in lines for x, y in line)


class TestSaveCourtFrame:
    def test_a_new_clip_gets_a_complete_annotation_with_that_frame(self, tmp_path: Path) -> None:
        truth = _truth()
        directory = tmp_path / "c1"
        save_court_frame(directory, clip_id="c1", n_frames=50, frame=7, points={k: truth[k] for k in _SURE})
        annotation = load_annotation(directory, clip_id="c1", n_frames=50)
        assert set(annotation.keypoints) == {7} and set(annotation.keypoints[7]) == set(_SURE)
        assert annotation.boxes == [] and frame_points(directory, frame=7) == {k: truth[k] for k in _SURE}

    def test_only_that_frame_changes_and_the_rest_of_the_clip_is_kept(self, tmp_path: Path) -> None:
        truth = _truth()
        directory = tmp_path / "c1"
        box = AnnotatedBox(frame=2, track_id=1, x=1, y=2, w=3, h=4, cls=TrackClass.PLAYER)
        segments = [Segment(start=1, end=20, kind=SegmentKind.LIVE), Segment(start=21, end=50, kind=SegmentKind.REPLAY)]
        save_annotation(ClipAnnotation(clip_id="c1", boxes=[box], segments=segments,
                                       keypoints={3: {k: truth[k] for k in _SURE}}), directory)
        moved = {k: (u + 1, v) for k, (u, v) in truth.items() if k in _SURE}
        save_court_frame(directory, clip_id="c1", n_frames=50, frame=9, points=moved)
        annotation = load_annotation(directory, clip_id="c1", n_frames=50)
        assert annotation.boxes == [box] and annotation.segments == segments
        assert annotation.keypoints[3] == {k: truth[k] for k in _SURE} and annotation.keypoints[9] == moved

    def test_saving_no_points_removes_the_frame(self, tmp_path: Path) -> None:
        truth = _truth()
        directory = tmp_path / "c1"
        save_court_frame(directory, clip_id="c1", n_frames=50, frame=7, points={k: truth[k] for k in _SURE})
        save_court_frame(directory, clip_id="c1", n_frames=50, frame=7, points={})
        assert load_annotation(directory, clip_id="c1", n_frames=50).keypoints == {}
        assert frame_points(directory, frame=7) == {}

    @pytest.mark.parametrize("ids", [("c_bl", "c_tl", "m_bl"), ("m_bl", "cc_b", "cc_t", "c_bl")])
    def test_points_that_cannot_be_checked_are_saved_all_the_same(self, tmp_path: Path, ids: tuple[str, ...]) -> None:
        """A central view shows little more than the halfway line: its points still measure a calibration."""
        truth = _truth()
        save_court_frame(tmp_path / "c1", clip_id="c1", n_frames=50, frame=7, points={k: truth[k] for k in ids})
        assert frame_points(tmp_path / "c1", frame=7) == {k: truth[k] for k in ids}

    @pytest.mark.parametrize(("frame", "points", "mentions"), [
        (0, {"c_bl": (1.0, 2.0)}, "0"),
        (51, {"c_bl": (1.0, 2.0)}, "51"),
        (7, {"zz": (1.0, 2.0)}, "zz"),
    ])
    def test_what_is_not_a_court_point_of_the_clip_is_not_saved(self, tmp_path: Path, frame: int,
                                                                points: dict[str, tuple[float, float]],
                                                                mentions: str) -> None:
        directory = tmp_path / "c1"
        with pytest.raises(ValueError, match=mentions):
            save_court_frame(directory, clip_id="c1", n_frames=50, frame=frame, points=points)
        assert not directory.exists()

    def test_two_frames_saved_at_the_same_time_are_both_kept_regression(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Both read the clip before either wrote it, and the second write dropped the first frame."""
        truth = _truth()
        directory, points = tmp_path / "c1", {k: truth[k] for k in _SURE}
        save_court_frame(directory, clip_id="c1", n_frames=50, frame=3, points=points)
        both_have_read = threading.Barrier(2)

        def slow_load(*args: object, **kwargs: object) -> ClipAnnotation:
            annotation = load_annotation(*args, **kwargs)
            with contextlib.suppress(threading.BrokenBarrierError):  # saved one at a time, nobody else comes
                both_have_read.wait(timeout=0.3)
            return annotation

        monkeypatch.setattr(court_annotation, "load_annotation", slow_load)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda f: save_court_frame(directory, clip_id="c1", n_frames=50, frame=f, points=points), (7, 20)))
        assert set(load_annotation(directory, clip_id="c1", n_frames=50).keypoints) == {3, 7, 20}

    def test_a_frame_never_annotated_has_no_points(self, tmp_path: Path) -> None:
        assert frame_points(tmp_path / "c1", frame=4) == {}


def _grey_video(path: Path, frames: int) -> None:
    """Frame n (from 1) is a flat grey of level 40 n: which frame a picture is can be read back."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for number in range(1, frames + 1):
        writer.write(np.full((48, 64, 3), 40 * number, dtype=np.uint8))
    writer.release()


class TestExtractCourtFrames:
    def test_the_listed_frames_are_written_numbered_from_1_as_the_bench_reads_them(self, tmp_path: Path) -> None:
        video = tmp_path / "c1.mp4"
        _grey_video(video, frames=6)
        ticks: list[int] = []
        written = extract_court_frames(video, [5, 2], tmp_path / "bench", clip_id="c1", fps=30.0,
                                       on_frame=lambda: ticks.append(1))
        assert written == [2, 5] and len(ticks) == 2
        for frame in (2, 5):
            picture = cv2.imread(str(court_frame_path(tmp_path / "bench", "c1", frame)))
            assert abs(float(picture.mean()) - 40 * frame) < 8
        assert sorted(p.name for p in court_frame_path(tmp_path / "bench", "c1", 2).parent.iterdir()) == ["2.jpg", "5.jpg"]

    def test_frames_already_on_disk_are_not_written_again(self, tmp_path: Path) -> None:
        video = tmp_path / "c1.mp4"
        _grey_video(video, frames=6)
        extract_court_frames(video, [2], tmp_path / "bench", clip_id="c1", fps=30.0)
        first = court_frame_path(tmp_path / "bench", "c1", 2).stat().st_mtime_ns
        assert extract_court_frames(video, [2, 4], tmp_path / "bench", clip_id="c1", fps=30.0) == [4]
        assert court_frame_path(tmp_path / "bench", "c1", 2).stat().st_mtime_ns == first

    def test_a_frame_past_the_end_of_the_video_is_not_invented(self, tmp_path: Path) -> None:
        video = tmp_path / "c1.mp4"
        _grey_video(video, frames=3)
        assert extract_court_frames(video, [2, 9], tmp_path / "bench", clip_id="c1", fps=30.0) == [2]
        assert not court_frame_path(tmp_path / "bench", "c1", 9).exists()

    def test_a_picture_cut_short_by_a_write_error_is_not_taken_for_extracted_regression(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A full disk left half a JPEG, and the next run skipped that frame because the file was there."""
        video, bench = tmp_path / "c1.mp4", tmp_path / "bench"
        _grey_video(video, frames=3)

        def half(path: Path, content: bytes) -> int:
            with path.open("wb") as handle:
                handle.write(content[: len(content) // 2])
            raise OSError(28, "No space left on device")

        with monkeypatch.context() as full_disk:
            full_disk.setattr(Path, "write_bytes", half)
            with pytest.raises(OSError, match="No space"):
                extract_court_frames(video, [2], bench, clip_id="c1", fps=30.0)
        assert list(court_frame_path(bench, "c1", 2).parent.iterdir()) == []
        assert extract_court_frames(video, [2], bench, clip_id="c1", fps=30.0) == [2]
