"""Which shots of a broadcast are replays (#19): those that show, in order, what an earlier one already did."""

from __future__ import annotations

import weakref
from collections.abc import Iterator, Sequence

import numpy as np
import pytest
from pydantic import ValidationError

from playreveal.broadcast.pictures import PictureLog
from playreveal.broadcast.replays import find_replays
from playreveal.config import CourtTrackingConfig, ReplayConfig
from playreveal.court.propagation import shot_starts
from tests.unit.broadcast_scene import FPS, again, on_air, play, wipe

pytestmark = pytest.mark.unit

_CFG, _TRACK = ReplayConfig(), CourtTrackingConfig()

Shot = Sequence[np.ndarray]


def _joined(*shots: Shot, wipes: bool = True) -> tuple[list[np.ndarray], list[range]]:
    """The video of those shots, with a wipe from each to the next, and the frames where each of them is alone."""
    video, alone = list(shots[0]), [range(len(shots[0]))]
    for shot in shots[1:]:
        video += wipe(video[-1], shot[0]) if wipes else []
        alone.append(range(len(video), len(video) + len(shot)))
        video += shot
    return video, alone


def _found(video: Shot, fps: float = FPS) -> list[range]:
    log = PictureLog(fps, _CFG)
    cuts = list(shot_starts(log.watch(video), _TRACK))
    return find_replays(log, cuts, _CFG, _TRACK)


def _frames(stretches: Sequence[range]) -> set[int]:
    return {number for stretch in stretches for number in stretch}


class TestFindReplays:
    @pytest.mark.parametrize("speed", [0.5, 0.7, 1.0, 1.4])
    def test_a_shot_seen_again_at_any_speed_is_a_replay_with_the_wipes_around_it(self, speed: float) -> None:
        video, (before, replay, after) = _joined(on_air(play(1)), again(play(1), speed), on_air(play(2)))
        (found,) = _found(video)
        assert before.stop <= found.start <= replay.start and replay.stop <= found.stop <= after.start

    def test_it_may_be_of_any_shot_before_and_there_may_be_several_in_a_row(self) -> None:
        """The best plays of the quarter, in a timeout: one after the other, without a wipe."""
        reel, _ = _joined(again(play(1)), again(play(3), 0.8), wipes=False)
        video, (*_, last, best, after) = _joined(*(on_air(play(seed)) for seed in (1, 2, 3)), reel, on_air(play(4)))
        (found,) = _found(video)
        assert last.stop <= found.start <= best.start and best.stop <= found.stop <= after.start

    def test_one_whose_play_was_hidden_by_another_replay_is_told_by_the_end_of_it(self) -> None:
        """The play went on while the replay of the one before was on air: only its last two seconds were seen live."""
        video, (*_, end, replay, after) = _joined(on_air(play(1)), on_air(play(2)[-50:]), again(play(2)), on_air(play(3)))
        (found,) = _found(video)
        assert end.stop <= found.start <= replay.start and replay.stop <= found.stop <= after.start

    @pytest.mark.parametrize("pace", [0.06, 0.03])
    def test_one_where_hardly_anybody_moves_is_told_from_what_the_score_bar_does_not_cover(self, pace: float) -> None:
        """A free throw: the camera and nine people are still, and the score bar, which is gone in the replay, is larger
        than all that moves; in the quietest, so is its clock, that changes and is not taken for part of the bar."""
        still = play(5, pace=pace)
        video, (_, _, replay, _) = _joined(on_air(play(1)), on_air(still), again(still), on_air(play(2)))
        assert set(replay) <= _frames(_found(video))

    @pytest.mark.parametrize("fps", [12.5, 50.0])
    def test_what_is_looked_at_depends_on_time_and_not_on_frames(self, fps: float) -> None:
        first, second = (play(seed, fps=fps, pace=0.5) for seed in (1, 2))
        video, (live, replay, after) = _joined(on_air(first, fps=fps), again(first), on_air(second, fps=fps))
        found = _frames(_found(video, fps))
        assert set(replay) <= found and not found & {*live, *after}


class TestLivePlayIsNotAReplay:
    def test_other_people_in_front_of_the_same_camera_are_another_play(self) -> None:
        """Two fast breaks look alike: the camera sweeps the same hall."""
        assert _found(_joined(on_air(play(1)), on_air(play(1, people=1)), on_air(play(1, people=2)))[0]) == []

    def test_a_hall_where_nothing_moves_is_always_the_same_picture(self) -> None:
        """Two timeouts seen from where the camera rests."""
        empty = [play(1)[0]] * 100
        assert _found(_joined(on_air(play(2)), again(empty, 1.0), on_air(play(3)), again(empty, 1.0, seed=1))[0]) == []

    def test_the_wipe_that_always_looks_the_same_is_not_one_by_itself(self) -> None:
        assert _found(_joined(*(on_air(play(seed)) for seed in (1, 2, 3, 4)))[0]) == []

    @pytest.mark.parametrize("video", [[], play(1)[:1], play(1)], ids=["no frames", "one frame", "one shot"])
    def test_without_an_earlier_shot_there_is_nothing_to_see_again(self, video: Shot) -> None:
        assert _found(video) == []


@pytest.mark.parametrize("wrong", [
    {"speeds": (1.8, 0.3)}, {"speeds": (0.0, 1.8)}, {"speeds": (0.3, float("inf"))},
    {"graphics_gap": (-1, 3)}, {"graphics_gap": (9, 0)},
])
def test_thresholds_that_make_no_sense_are_refused(wrong: dict[str, tuple[float, float]]) -> None:
    """Before the video goes by: with some, no replay would be found and nobody would know; others fail at the end of it."""
    with pytest.raises(ValidationError):
        ReplayConfig(**wrong)


def test_the_pictures_go_on_as_they_came_and_only_a_few_of_all_the_video_are_kept_whole() -> None:
    """Those of two hours would take 40 GB. The few are for the burnt-in graphics, which come and go."""
    gone_by: list[weakref.ref[np.ndarray]] = []

    def pictures() -> Iterator[np.ndarray]:
        for number in range(1000):
            picture = np.full((36, 64), number % 256, np.uint8)
            gone_by.append(weakref.ref(picture))
            yield picture

    log = PictureLog(1.0, _CFG)
    assert all(picture is gone_by[number]() for number, picture in enumerate(log.watch(pictures())))
    kept = [number for number, picture in enumerate(gone_by) if picture() is not None]
    (gap,) = set(np.diff(kept))
    assert log.frames == 1000 and 2 < len(kept) <= _CFG.graphics_views and kept[-1] + gap >= 1000


@pytest.mark.parametrize("size", [37, 250, 999, 1000])
@pytest.mark.parametrize("known", [True, False], ids=["of a known length", "of an unknown length"])
def test_a_video_that_goes_by_in_parts_leaves_the_same_as_in_one_go(size: int, known: bool) -> None:
    """A match does (#17): neither where a part begins nor how many there are may change which pictures are looked at."""
    pictures = [np.full((36, 64), number % 256, np.uint8) for number in range(1000)]
    whole, together = PictureLog(12.0, _CFG), PictureLog(12.0, _CFG)
    assert len(list(whole.watch(pictures))) == 1000
    for first in range(0, 1000, size):
        part = PictureLog(12.0, _CFG, first=first, total=1000 if known else size)
        gone_by = list(part.watch(pictures[first : first + size]))
        together.add(part.kept(), len(gone_by))
    assert together.frames == whole.frames == 1000
    expected, kept = whole.kept(), together.kept()
    assert list(kept) == list(expected) and len(expected["small"]) == 1000 and len(expected["views"]) > 60
    assert all(np.array_equal(kept[name], expected[name]) for name in expected)
