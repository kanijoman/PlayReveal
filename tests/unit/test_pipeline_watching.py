"""The pass over the video of a match (#17): it goes by in parts, and one that is interrupted goes on where it was."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import polars as pl
import pytest

from playreveal.camera.calibration import MatchCamera
from playreveal.config import CameraConfig, CourtTrackingConfig, Phase1Config
from playreveal.court.matching import extract_features
from playreveal.detection.detector import Detector, Found
from playreveal.detection.models import DetectionClass
from playreveal.identification.models import Looks
from playreveal.ingestion.preprocessor import ProcessedFrame
from playreveal.ingestion.video_reader import VideoFrame
from playreveal.pipeline.match_court import MatchCourt
from playreveal.pipeline.watching import Part, everyone_in, watch
from tests.unit.broadcast_scene import again, on_air, play
from tests.unit.camera_scene import panning_camera, pictures_of

pytestmark = pytest.mark.unit

_FPS = 25.0


@cache
def _pictures() -> list[np.ndarray]:
    """A play, another one, and the replay of the first."""
    return [*on_air(play(1)), *on_air(play(2)), *again(play(1), 1.0)]


@cache
def _camera() -> MatchCamera:
    looks = panning_camera(200)
    keyframes = looks.take(np.arange(0, 200, 20))
    features = [extract_features(grey, CourtTrackingConfig(), None) for grey in pictures_of(keyframes, 1)]
    return MatchCamera(list(range(10)), features, keyframes, 1.0, None, CameraConfig(), CourtTrackingConfig())


class _Video:
    """A video of those grey pictures, one every 40 ms."""

    effective_fps = _FPS

    def __init__(self, pictures: Sequence[np.ndarray], announced: int | None = None) -> None:
        self._pictures, self.read = pictures, 0
        self.effective_total_frames = len(pictures) if announced is None else announced
        self.metadata = SimpleNamespace(width=640, height=360)

    def frames(self, after: Sequence[float] = ()) -> Iterator[VideoFrame]:
        assert list(after) == [40.0 * number for number in range(len(after))]
        for number in range(len(after), len(self._pictures)):
            self.read += 1
            yield VideoFrame(number, 40.0 * number, cv2.cvtColor(self._pictures[number], cv2.COLOR_GRAY2BGR))


class _Detector(Detector):
    """Whoever it sees is as far to the right as the frame is late. It fails, or everything stops, in the frames asked for."""

    def __init__(self, fails: Sequence[int] = (), stops: int | None = None) -> None:
        super().__init__(0.45)
        self._fails, self._stops, self.seen = fails, stops, []

    def load(self) -> None: ...

    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        numbers = [frame.source_frame.index for frame in frames]
        if self._stops in numbers:
            raise KeyboardInterrupt
        if set(self._fails) & set(numbers):
            raise RuntimeError("CUDA error")
        self.seen += numbers
        return [[((n, 10.0, n + 20.0, 60.0), DetectionClass.PLAYER, 0.9)] * (n % 3) for n in numbers]


def _cfg(part: int = 10_000) -> Phase1Config:
    """The settings with parts of so many frames."""
    return Phase1Config(part_length_s=part / _FPS)


def _watched(folder: Path, video: _Video, detector: _Detector | None = None, *, part: int = 10_000,
             camera: MatchCamera | None = None, looks: object = None, progress_cb: Callable[[int, int], None] = lambda done, total: None) -> list[Part]:
    return watch(video, detector or _Detector(), looks, camera, _cfg(part), folder, progress_cb)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def whole(tmp_path_factory: pytest.TempPathFactory) -> list[Part]:
    """The video in one go."""
    return _watched(tmp_path_factory.mktemp("one"), _Video(_pictures()), camera=_camera())


@pytest.fixture(scope="module")
def done(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[Part]]:
    """Its first ten seconds in parts of 80 frames, that nobody interrupted, and where they were left."""
    folder = tmp_path_factory.mktemp("done")
    return folder, _watched(folder, _Video(_pictures()[:250]), part=80, camera=_camera())


def _same(one: Sequence[Part], other: Sequence[Part]) -> bool:
    return len(one) == len(other) and all(
        a.detections.equals(b.detections) and all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:], strict=True))
        for a, b in zip(one, other, strict=True))


class TestParts:
    @pytest.mark.parametrize("part", [80, 200, 304], ids=["several in a shot", "just at the cuts", "across a cut"])
    def test_what_is_known_of_a_video_does_not_depend_on_them(self, tmp_path: Path, whole: list[Part], part: int) -> None:
        parts = _watched(tmp_path, _Video(_pictures()), camera=_camera(), part=part)
        assert len(whole) == 1 and [len(p.instants) for p in parts[:-1]] == [part] * (600 // part)
        assert pl.concat([p.detections for p in parts]).equals(whole[0].detections)
        assert np.concatenate([p.instants for p in parts]).tolist() == whole[0].instants.tolist() == [40.0 * n for n in range(600)]

        (court, replays), (expected, _) = (MatchCourt(camera=_camera()).across(seen, _Video([]), _cfg())  # type: ignore[arg-type]
                                           for seen in (parts, whole))
        assert court.cuts == expected.cuts == {200, 400} and replays == [range(400, 600)]
        assert court.stretches == expected.stretches == [range(0, 200), range(200, 400)]
        frames = np.arange(400)
        feet = np.tile([320.0, 250.0], (400, 1))
        assert np.abs(court.places(frames, feet) - expected.places(frames, feet)).max() < 0.03

    @pytest.mark.parametrize("frames", [0, 1, 79, 80, 81, 160])
    def test_the_last_one_is_what_is_left(self, tmp_path: Path, frames: int) -> None:
        """Also if it is nothing: a video that ends with a part."""
        for detector in (_Detector(), _Detector()):
            parts = _watched(tmp_path, _Video(_pictures()[:frames]), detector, part=80, camera=_camera())
            assert [len(p.instants) for p in parts] == [80] * (frames // 80) + [frames % 80]
            court, replays = MatchCourt(camera=_camera()).across(parts, _Video([]), _cfg())  # type: ignore[arg-type]
            assert court.frames.tolist() == list(range(frames)) and not court.cuts and not replays

    def test_the_frames_gone_by_are_told_and_how_many_there_should_be(self, tmp_path: Path) -> None:
        told: list[tuple[int, int]] = []
        _watched(tmp_path, _Video(_pictures()[:100], announced=120), part=80, progress_cb=lambda *at: told.append(at))
        assert told[0] == (0, 120) and told[-1] == (100, 120) and [at for at, _ in told] == sorted({at for at, _ in told})
        assert len(told) > 10


class _Looks:
    """How each one looks: like the number of the frame, as their pictures are 21 px wide and start there."""

    def look(self, pictures: Sequence[np.ndarray], hidden: np.ndarray) -> Looks:
        assert all(picture.shape[0] == 51 for picture in pictures)
        n = len(pictures)
        return Looks(np.zeros((n, 3), np.float16), np.array([[p.shape[1], p.mean()] for p in pictures], np.float32).reshape(n, 2),
                     np.zeros((n, 6), np.float16), np.asarray(hidden, np.float16))


class TestLooks:
    @pytest.mark.parametrize("part", [16, 80, 10_000])
    def test_people_are_looked_at_every_so_often_and_each_look_is_of_one_of_them(self, tmp_path: Path, part: int) -> None:
        video = _Video(_pictures()[:100])
        people, looks = everyone_in(_watched(tmp_path, video, part=part, looks=_Looks()))
        looked = people.filter(pl.col("look").is_not_null())
        assert looked["frame_idx"].unique(maintain_order=True).to_list() == [n for n in range(0, 100, 8) if n % 3]  # 0.33 s
        assert looked["look"].to_list() == list(range(len(looks.roles)))
        frames = list(video.frames())
        for frame, look, x in looked.select("frame_idx", "look", "x_min").rows():
            assert looks.style[look, 1] == pytest.approx(frames[frame].bgr[10:61, int(x):int(x) + 21].mean(), abs=1e-3)

    def test_those_of_a_part_that_is_done_are_kept(self, tmp_path: Path) -> None:
        first, again = (everyone_in(_watched(tmp_path, _Video(_pictures()[:100]), part=80, looks=_Looks())) for _ in range(2))
        assert first[0].equals(again[0]) and all(np.array_equal(a, b) for a, b in zip(first[1], again[1], strict=True))

    def test_without_what_looks_at_them_there_are_none(self, tmp_path: Path) -> None:
        people, looks = everyone_in(_watched(tmp_path, _Video(_pictures()[:40])))
        assert people.height and people["look"].null_count() == people.height and len(looks.roles) == 0


class TestAtTheSameTime:
    """#61: in a row, the GPU waits for the frames to be read and for the camera, and they wait for it."""

    def test_the_next_frames_are_read_while_some_are_looked_at(self, tmp_path: Path) -> None:
        class Video(_Video):
            def frames(self, after: Sequence[float] = ()) -> Iterator[VideoFrame]:
                for frame in super().frames(after):
                    if frame.index == 8:  # the first of the second batch
                        more.set()
                    yield frame

        class Detector(_Detector):
            def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
                waited.append(more.wait(5.0))
                return super()._find(frames)

        more, waited = threading.Event(), []
        _watched(tmp_path, Video(_pictures()[:16]), Detector())
        assert waited == [True, True]

    def test_and_the_next_ones_are_looked_at_while_the_camera_is_followed(self, tmp_path: Path) -> None:
        class Detector(_Detector):
            def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
                if frames[0].source_frame.index == 8:
                    more.set()
                return super()._find(frames)

        more, waited = threading.Event(), []
        _watched(tmp_path, _Video(_pictures()[:16]), Detector(), progress_cb=lambda done, _: waited.append(done == 0 or more.wait(5.0)))
        assert waited == [True, True, True]

    def test_nothing_goes_on_when_one_of_them_fails(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(_camera: MatchCamera, grays: Iterator[np.ndarray], _fps: float) -> None:
            next(grays)
            raise ValueError("no camera")

        monkeypatch.setattr("playreveal.pipeline.watching.follow", broken)
        threads, video = threading.active_count(), _Video(_pictures())
        with pytest.raises(ValueError, match="no camera") as failure:  # which keeps alive all that was going on
            _watched(tmp_path, video, camera=_camera())
        assert threading.active_count() == threads and video.read < 600 and failure.tb is not None


class TestAnInterruptedPass:
    @pytest.mark.parametrize(("stops", "seen_again"), [(3, 0), (85, 80), (239, 160)])
    def test_it_goes_on_with_the_part_that_it_left_half_done(
        self, tmp_path: Path, done: tuple[Path, list[Part]], stops: int, seen_again: int
    ) -> None:
        video, detector = _Video(_pictures()[:250]), _Detector()
        with pytest.raises(KeyboardInterrupt):
            _watched(tmp_path, video, _Detector(stops=stops), part=80, camera=_camera())
        assert _same(_watched(tmp_path, video, detector, part=80, camera=_camera()), done[1])
        assert detector.seen == list(range(seen_again, 250))
        assert (detector.failures.frames, detector.failures.failed) == (250, 0)

    def test_what_is_done_is_not_done_again(self, done: tuple[Path, list[Part]]) -> None:
        (folder, parts), video, detector, told = done, _Video(_pictures()[:250]), _Detector(), []
        assert _same(_watched(folder, video, detector, part=80, camera=_camera(), progress_cb=lambda *at: told.append(at)), parts)
        assert video.read == 0 and detector.seen == [] and told == [(250, 250)]

    def test_a_part_in_which_the_detector_failed_is_done_again(self, tmp_path: Path) -> None:
        """Those of the next analysis may go well: the GPU had run out of memory."""
        failing, detector = _Detector(fails=[100, 101]), _Detector()
        _watched(tmp_path, _Video(_pictures()[:250]), failing, part=80)
        assert (failing.failures.frames, failing.failures.failed) == (250, 2)
        parts = _watched(tmp_path, _Video(_pictures()[:250]), detector, part=80)
        assert detector.seen == list(range(80, 250)) and detector.failures.failed == 0
        assert pl.concat([p.detections for p in parts]).filter(pl.col("frame_idx") == 100).height == 1

    def test_one_that_can_only_end_badly_stops(self, tmp_path: Path) -> None:
        """Without a GPU no frame goes well, and the rest of a match takes half an hour."""
        failing, video, detector = _Detector(fails=range(600)), _Video(_pictures()), _Detector()
        assert len(_watched(tmp_path, video, failing, part=80)) == 1 and video.read == 80 and failing.failures.ratio == 1.0
        assert len(_watched(tmp_path, video, detector, part=80)) == 8 and detector.seen == list(range(600))

    def test_so_is_one_that_cannot_be_read(self, tmp_path: Path) -> None:
        done, detector = _watched(tmp_path, _Video(_pictures()[:250]), part=80), _Detector()
        (broken, _) = sorted(tmp_path.glob("*1.*"))
        broken.write_bytes(broken.read_bytes()[:100])
        assert _same(_watched(tmp_path, _Video(_pictures()[:250]), detector, part=80), done)
        assert detector.seen == list(range(80, 250))
