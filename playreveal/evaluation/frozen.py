"""Frozen stretches of a clip: the picture stops changing and the bench would score it as live play (#126).

A pause (the pause icon over a still picture) or a stuck stream repeats the same frames: every
candidate is then measured on a handful of images repeated dozens of times. They belong in
segments.json as `other`. Frames count from 1, as everywhere in the bench.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from playreveal.config import EvaluationConfig
from playreveal.evaluation.annotations import ClipAnnotation, SegmentKind, frame_ranges


def changed_fractions(frames: Iterable[np.ndarray], *, pixel_delta: int) -> Iterator[float]:
    """Share of pixels whose gray level moves by more than *pixel_delta*, per pair of consecutive frames."""
    previous: np.ndarray | None = None
    for frame in frames:
        gray = frame.astype(np.int16)
        if previous is not None:
            yield float((np.abs(gray - previous) > pixel_delta).mean())
        previous = gray


def frozen_ranges(
    fractions: Sequence[float], *, max_changed_fraction: float, min_frames: int
) -> list[tuple[int, int]]:
    """Inclusive frame ranges where the picture does not change.

    `fractions[i]` is the change between frame i+1 and i+2. A run of consecutive still pairs covers
    both frames of each pair; runs shorter than *min_frames* are dropped. Runs are never merged across
    a moving pair: a 25 fps source in a 30 fps file repeats one frame in five, and joining the runs
    around those would flag all the play in between (measured on the bench clips, #126).
    """
    runs: list[list[int]] = []  # [first frame, last frame]
    for i, fraction in enumerate(fractions):
        if fraction >= max_changed_fraction:
            continue
        if runs and runs[-1][1] == i + 1:  # the previous pair is still too: the run goes on
            runs[-1][1] = i + 2
        else:
            runs.append([i + 1, i + 2])
    return [(a, b) for a, b in runs if b - a + 1 >= min_frames]


def scan_frozen(
    video_path: Path, cfg: EvaluationConfig, on_frame: Callable[[], None] | None = None
) -> list[tuple[int, int]]:
    """Frozen ranges of a video file, reading every source frame (*on_frame* is called once per frame)."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))

    def grays() -> Iterator[np.ndarray]:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            if on_frame is not None:
                on_frame()
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    try:
        fractions = list(changed_fractions(grays(), pixel_delta=cfg.frozen_pixel_delta))
    finally:
        capture.release()
    return frozen_ranges(
        fractions, max_changed_fraction=cfg.frozen_max_changed_fraction, min_frames=cfg.frozen_min_frames)


def _counts_as_live(annotation: ClipAnnotation | None, frame: int) -> bool:
    if annotation is None or not annotation.segments:
        return True  # without segments every frame is scored as live play
    return annotation.segment_kind(frame) == SegmentKind.LIVE


def frozen_warning(clip_id: str, ranges: list[tuple[int, int]], annotation: ClipAnnotation | None) -> str | None:
    """The AVISO for the frozen frames that would still be scored as live play, or None.

    A stretch already marked `other` (or any non-live kind) in segments.json raises nothing.
    """
    live = [f for a, b in ranges for f in range(a, b + 1) if _counts_as_live(annotation, f)]
    if not live:
        return None
    return (f"{len(live)} fotogramas congelados (la imagen no cambia: emisión atascada o pausa) puntuarían como "
            f"directo: {frame_ranges(live)} (numeración del banco; en CVAT {frame_ranges([f - 1 for f in live])}). "
            f"Márcalos `other` en segments.json y el resto del clip como `live` (o `replay`/`transition`)")
