"""Frozen stretches of a clip: the picture stops changing and would be scored as live play (#126)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from playreveal.config import EvaluationConfig
from playreveal.evaluation.annotations import ClipAnnotation, Segment, SegmentKind
from playreveal.evaluation.frozen import (
    changed_fractions,
    frozen_ranges,
    frozen_warning,
    incomplete_scan_warning,
    scan_frozen,
)

pytestmark = pytest.mark.unit

_KW = {"max_changed_fraction": 0.001, "min_frames": 5}
_MOVING, _STILL = 0.3, 0.0  # fraction of pixels that changed between a frame and the next


class TestFrozenRanges:
    """`fractions[i]` is the change between frame i+1 and frame i+2 (bench frames count from 1)."""

    def test_still_pairs_are_a_range_that_includes_both_frames_of_each_pair(self) -> None:
        fractions = [_MOVING, _MOVING, *[_STILL] * 5, _MOVING]  # pairs 3..7 are still: frames 3..8
        assert frozen_ranges(fractions, **_KW) == [(3, 8)]

    def test_a_short_pause_is_not_a_frozen_stretch(self) -> None:
        assert frozen_ranges([_MOVING, _STILL, _STILL, _MOVING], **_KW) == []

    def test_a_renewed_picture_splits_the_stretch(self) -> None:
        """bfl-zamora-1 ends in 310-330 and 332-352: the picture changes once in between."""
        fractions = [*[_STILL] * 20, _MOVING, *[_STILL] * 20]
        assert frozen_ranges(fractions, **_KW) == [(1, 21), (22, 42)]

    def test_a_repeated_frame_every_few_frames_is_not_a_frozen_stretch_regression(self) -> None:
        """A 25 fps source in a 30 fps file repeats one frame in five: with real play in between it is not
        a stuck picture. Merging the runs around a moving pair flagged all of domusa-caceres-1 (#126)."""
        assert frozen_ranges([_MOVING, _MOVING, _MOVING, _MOVING, _STILL] * 20, **_KW) == []

    def test_real_motion_between_two_stretches_keeps_them_apart(self) -> None:
        fractions = [*[_STILL] * 6, *[_MOVING] * 10, *[_STILL] * 6]
        assert frozen_ranges(fractions, **_KW) == [(1, 7), (17, 23)]

    def test_a_stretch_that_reaches_the_last_frame_is_closed(self) -> None:
        assert frozen_ranges([_MOVING, *[_STILL] * 9], **_KW) == [(2, 11)]

    @pytest.mark.parametrize("fractions", [[], [_STILL]])
    def test_too_few_frames_have_nothing_frozen(self, fractions: list[float]) -> None:
        assert frozen_ranges(fractions, **_KW) == []

    def test_a_change_at_the_threshold_is_motion(self) -> None:
        assert frozen_ranges([0.001] * 9, **_KW) == []


class TestChangedFractions:
    @staticmethod
    def _frame(value: int = 0) -> np.ndarray:
        return np.full((10, 10), value, dtype=np.uint8)

    def test_identical_frames_change_nothing(self) -> None:
        assert list(changed_fractions([self._frame(), self._frame()], pixel_delta=25)) == [0.0]

    def test_compression_noise_below_the_delta_is_not_a_change(self) -> None:
        assert list(changed_fractions([self._frame(100), self._frame(120)], pixel_delta=25)) == [0.0]

    def test_a_moved_block_changes_its_area(self) -> None:
        moved = self._frame()
        moved[:2, :5] = 255  # 10 of the 100 pixels
        assert list(changed_fractions([self._frame(), moved], pixel_delta=25)) == [0.1]

    def test_one_fraction_per_pair_of_consecutive_frames(self) -> None:
        assert len(list(changed_fractions([self._frame()] * 4, pixel_delta=25))) == 3


class TestAStillCameraIsNotAFrozenPicture:
    """Symptom: the alarm went off in a timeout, with the camera still and hardly anybody moving (adareva-sevilla-1,
    1802-1807, #182). What tells them apart is the grain of the camera, which a picture that repeats does not have:
    at the default thresholds, with shares and levels measured on the bench and on two whole matches."""

    @staticmethod
    def _ten_frames(share: float, levels: int) -> list[np.ndarray]:
        """A picture where, from each frame to the next, that *share* of its pixels changes by that many *levels*."""
        rng = np.random.default_rng(0)
        frames = [np.full((100, 200), 100, dtype=np.uint8)]
        for _ in range(9):
            changed = rng.permutation(20_000).reshape(100, 200) < share * 20_000
            frames.append(np.where(changed, np.where(frames[-1] == 100, 100 + levels, 100), frames[-1]).astype(np.uint8))
        return frames

    @pytest.mark.parametrize(("share", "levels", "frozen"), [
        pytest.param(0.0014, 10, False, id="an empty court in a timeout"),
        pytest.param(0.0, 0, True, id="a stuck picture"),
        pytest.param(0.12, 4, True, id="a stuck picture, encoded again"),
        pytest.param(0.0001, 40, True, id="a stuck picture with a spot of the encoder"),
    ])
    def test_the_grain_of_the_camera_tells_them_apart_regression(self, share: float, levels: int, frozen: bool) -> None:
        cfg = EvaluationConfig()
        fractions = list(changed_fractions(self._ten_frames(share, levels), pixel_delta=cfg.frozen_pixel_delta))
        found = frozen_ranges(fractions, max_changed_fraction=cfg.frozen_max_changed_fraction,
                              min_frames=cfg.frozen_min_frames)
        assert found == ([(1, 10)] if frozen else [])


class TestWarning:
    @staticmethod
    def _truth(*segments: tuple[int, int, SegmentKind]) -> ClipAnnotation:
        return ClipAnnotation(clip_id="c1", segments=[Segment(start=a, end=b, kind=k) for a, b, k in segments])

    def test_frozen_frames_marked_as_not_live_raise_no_warning(self) -> None:
        truth = self._truth((1, 5, SegmentKind.LIVE), (6, 16, SegmentKind.OTHER), (17, 20, SegmentKind.LIVE))
        assert frozen_warning("c1", [(6, 16)], truth) is None

    def test_without_an_annotation_the_whole_stretch_is_reported_with_both_numberings(self) -> None:
        warning = frozen_warning("c1", [(6, 16), (30, 40)], None)
        assert warning is not None and "6-16, 30-40" in warning and "5-15, 29-39" in warning
        assert "22 fotogramas" in warning

    def test_without_segments_every_frozen_frame_still_counts_as_live(self) -> None:
        assert frozen_warning("c1", [(6, 16)], ClipAnnotation(clip_id="c1")) is not None

    def test_only_the_frames_still_counted_as_live_are_reported(self) -> None:
        truth = self._truth((1, 5, SegmentKind.LIVE), (6, 10, SegmentKind.OTHER), (11, 20, SegmentKind.LIVE))
        warning = frozen_warning("c1", [(6, 16)], truth)
        assert warning is not None and "11-16" in warning and "6-10" not in warning

    def test_no_frozen_stretch_no_warning(self) -> None:
        assert frozen_warning("c1", [], None) is None


class TestAScanThatDidNotSeeTheVideo:
    """Review of #142: a video that could not be read looked just like one with nothing frozen."""

    def test_a_file_that_is_not_a_video_raises_naming_only_the_file(self, tmp_path: Path) -> None:
        broken = tmp_path / "folder" / "c1.mp4"
        broken.parent.mkdir()
        broken.write_bytes(b"this is not a video")
        with pytest.raises(OSError, match="c1.mp4") as raised:
            scan_frozen(broken, EvaluationConfig())
        assert str(tmp_path) not in str(raised.value)

    def test_a_scan_that_read_fewer_frames_than_the_manifest_says_is_reported(self) -> None:
        warning = incomplete_scan_warning(12, 20)
        assert warning is not None and "12 de 20" in warning

    @pytest.mark.parametrize("frames_read", [20, 21])
    def test_a_complete_scan_raises_nothing(self, frames_read: int) -> None:
        assert incomplete_scan_warning(frames_read, 20) is None
