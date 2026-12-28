"""The pass over the whole video of a match (#17): who is in each frame, where the camera looks and a few of its pictures.

It is most of what an analysis takes. The video goes by in parts, each as if it were a video of its own, and what is known of
one is kept as soon as it ends: an analysis that was interrupted goes on with the next.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from itertools import count, islice
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl

from playreveal.broadcast.pictures import PictureLog
from playreveal.camera.calibration import MatchCamera
from playreveal.camera.path import follow
from playreveal.config import Phase1Config
from playreveal.court.matching import grey_picture
from playreveal.court.propagation import shot_starts
from playreveal.detection.detector import Detector
from playreveal.ingestion.preprocessor import FramePreprocessor
from playreveal.ingestion.video_reader import VideoFrame, VideoReader
from playreveal.pipeline.work import read_arrays, read_table, write_arrays, write_table
from playreveal.tables import detections_of
from playreveal.utils.iteration import ahead, in_batches

# Batches that may be waiting: of frames, which take 50 MB each in full HD, and of grey pictures, 2 MB. The camera is followed
# by fits and starts.
_FRAMES_AHEAD, _GRAYS_AHEAD = 3, 32


class Part(NamedTuple):
    """What is known of some frames in a row once they have gone by. Their numbers are those that they have in the video."""

    detections: pl.DataFrame  # who is in them (`tables.DETECTIONS`)
    instants: np.ndarray  # n, ms: all of them
    cuts: np.ndarray  # the first of each shot that begins after the first one
    ends: np.ndarray  # the pictures of the first and of the last: the next part may go on with the same shot
    placed: np.ndarray  # m, those where the camera is known, and its view in each (`CameraViews`)
    rotations: np.ndarray
    focals: np.ndarray
    small: np.ndarray  # of the pictures, what a `PictureLog` keeps
    views: np.ndarray
    view_numbers: np.ndarray


def watch(
    video: VideoReader, detector: Detector, camera: MatchCamera | None, cfg: Phase1Config, folder: Path,
    progress_cb: Callable[[int, int], None],
) -> list[Part]:
    """All the *video*, in parts: those that an earlier analysis left in *folder* and, from there on, the rest of it as it
    goes by. The last one is the only one that may be shorter.

    *progress_cb* is given the frames gone by and those that there should be (0 when the file does not say it).
    """
    size = max(1, round(cfg.part_length_s * video.effective_fps / cfg.detection_batch_size)) * cfg.detection_batch_size
    numbers, total, tally = count(), video.effective_total_frames, detector.failures
    parts = list(iter(lambda: _kept(folder, next(numbers)), None))
    instants = [instant for part in parts for instant in part.instants.tolist()]
    tally.frames += len(instants)  # and in none of them did the detector fail: those are not kept, it may go well the next time
    progress_cb(len(instants), total)
    if parts and len(parts[-1].instants) < size:
        return parts
    watcher, frames = _Watcher(detector, camera, cfg, video.effective_fps, total, progress_cb), video.frames(after=instants)
    while not parts or len(parts[-1].instants) == size:
        failed = tally.failed
        parts.append(watcher.part(size * len(parts), islice(frames, size)))
        if tally.failed == failed:
            _keep(folder, len(parts) - 1, parts[-1])
        elif tally.failed > cfg.max_failed_frame_ratio * max(total, tally.frames):
            break  # there is no way for the analysis to be good
    return parts


@dataclass(frozen=True)
class _Watcher:
    """What looks at the frames as they go by."""

    detector: Detector
    camera: MatchCamera | None
    cfg: Phase1Config
    fps: float
    total: int
    progress_cb: Callable[[int, int], None]

    def part(self, first: int, frames: Iterable[VideoFrame]) -> Part:
        """What there is to know of those *frames*, the *first* of which has that number.

        They are read, looked at and used to follow the camera at the same time, each thing in a thread of its own (#61):
        in a row, the GPU waits for the other two, and they for it.
        """
        found, log = [detections_of([])], PictureLog(self.fps, self.cfg.replays, first=first, total=self.total)
        instants: list[float] = []
        ends: list[np.ndarray] = []

        def as_they_come(batches: Iterable[tuple[list[float], list[np.ndarray], pl.DataFrame]]) -> Iterator[np.ndarray]:
            for times, grays, seen in batches:
                found.append(seen)
                instants.extend(times)
                for grey in grays:
                    ends[1:] = [grey]  # after the first, always the last
                    yield grey
                self.progress_cb(first + len(instants), self.total)

        with closing(ahead(self._detected(ahead(self._read(frames), _FRAMES_AHEAD)), _GRAYS_AHEAD)) as batches:
            cuts, placed, rotations, focals = self._followed(log.watch(as_they_come(batches)))
        return Part(pl.concat(found), np.array(instants), first + cuts, np.array(ends), first + placed, rotations, focals, **log.kept())

    def _read(self, frames: Iterable[VideoFrame]) -> Iterator[tuple[list[VideoFrame], list[np.ndarray]]]:
        """The frames in batches, and as the grey pictures that are all that the camera needs of them."""
        for batch in in_batches(frames, self.cfg.detection_batch_size):
            yield batch, [grey_picture(frame.bgr, self.cfg.court_tracking) for frame in batch]

    def _detected(
        self, batches: Iterable[tuple[list[VideoFrame], list[np.ndarray]]]
    ) -> Iterator[tuple[list[float], list[np.ndarray], pl.DataFrame]]:
        """The instants of each batch, its grey pictures and who is seen in it."""
        preprocessor = FramePreprocessor(target_size=self.cfg.target_frame_size)
        for batch, grays in batches:
            seen = self.detector.detect_batch([preprocessor.process(frame) for frame in batch])
            yield [frame.timestamp_ms for frame in batch], grays, detections_of(seen)

    def _followed(self, grays: Iterable[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The cuts, and where the camera is known and its views there. All of them go by also without a camera."""
        if self.camera is None:
            cuts = list(shot_starts(grays, self.cfg.court_tracking))
            return np.array(cuts, int), np.empty(0, int), np.empty((0, 3, 3)), np.empty(0)
        path = follow(self.camera, grays, self.fps)
        return np.array(path.cuts, int), path.frames, path.views.rotations, path.views.focals


def _files(folder: Path, number: int) -> tuple[Path, Path]:
    return folder / f"{number:04}.parquet", folder / f"{number:04}.npz"


def _keep(folder: Path, number: int, part: Part) -> None:
    table, arrays = _files(folder, number)
    write_table(table, part.detections)
    write_arrays(arrays, {name: array for name, array in part._asdict().items() if name != "detections"})


def _kept(folder: Path, number: int) -> Part | None:
    """What `_keep` left of that part, if it can be read whole."""
    table, arrays = _files(folder, number)
    detections, rest = read_table(table), read_arrays(arrays)
    return None if detections is None or rest is None else Part(detections, **rest)
