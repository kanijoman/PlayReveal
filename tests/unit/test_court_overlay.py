"""Graphics burnt into the picture (#164, #186): told from the scene because their edges never move.

Frames are windows over a textured canvas moved by a known camera (see test_court_propagation) with a score
bar and a logo drawn on top, as a broadcast does.
"""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.config import CourtTrackingConfig
from playreveal.court.overlay import static_overlay_mask
from tests.unit.test_court_propagation import _H, _W, _broadcast_graphics, _canvas, _frame

_CFG = CourtTrackingConfig()
_BAR, _LOGO = (slice(300, 350), slice(0, _W)), (slice(15, 45), slice(20, 100))


def _clip(steps: list[int], *, graphics: list[bool] | None = None, grain: float = 0.0) -> list[np.ndarray]:
    """One frame per camera step; *graphics* says in which ones the score bar and the logo are on air."""
    canvas = _canvas(12, grain=grain)
    frames = [_frame(canvas, t, players=2) for t in steps]
    return [_broadcast_graphics(f) if on else f for f, on in zip(frames, graphics or [True] * len(steps), strict=True)]


def _covers_only_the_graphics(mask: np.ndarray | None) -> bool:
    assert mask is not None and mask.shape == (_H, _W) and mask.dtype == bool
    elsewhere = mask.copy()
    for rows, columns in (_BAR, _LOGO):  # the mask grows a little around them
        elsewhere[max(0, rows.start - 12) : rows.stop + 12, max(0, columns.start - 12) : columns.stop + 12] = False
    return bool(mask[_BAR].mean() > 0.95 and mask[_LOGO].mean() > 0.95 and elsewhere.mean() < 0.01)


class TestStaticOverlayMask:
    @pytest.mark.parametrize("grain", [0.0, 15.0], ids=["flat patches", "grain everywhere"])
    def test_the_graphics_are_masked_and_nothing_else(self, grain: float) -> None:
        assert _covers_only_the_graphics(static_overlay_mask(_clip(list(range(0, 72, 3)), grain=grain), _CFG))

    def test_graphics_that_go_away_in_the_replays_are_still_masked_regression(self) -> None:
        """The mask was empty in every bench clip with replays (#186): the score bar is not on air during
        them, so its pixels did change, and the registration took the bar for a piece of the court."""
        steps = list(range(0, 72, 3))
        on_air = [not 8 <= i < 16 for i in range(len(steps))]  # a third of the clip is a replay
        assert _covers_only_the_graphics(static_overlay_mask(_clip(steps, graphics=on_air), _CFG))

    def test_a_camera_that_rests_most_of_the_clip_does_not_turn_the_court_into_graphics_regression(self) -> None:
        """mollet-sese-1 (#186): a still camera for more than half of the clip, then the play moves on."""
        steps = [0] * 60 + list(range(0, 72, 3))
        assert _covers_only_the_graphics(static_overlay_mask(_clip(steps), _CFG))

    def test_a_clip_without_graphics_masks_next_to_nothing(self) -> None:
        mask = static_overlay_mask(_clip(list(range(0, 72, 3)), graphics=[False] * 24), _CFG)
        assert mask is not None and mask.mean() < 0.01

    @pytest.mark.parametrize("steps", [[0] * 24, [0, 24, 48], []], ids=["fixed camera", "too few frames", "no frames"])
    def test_without_a_moving_camera_nothing_tells_graphics_from_court_regression(self, steps: list[int]) -> None:
        """Every edge of a fixed camera stays put: masking them all would leave no feature to follow."""
        assert static_overlay_mask(_clip(steps), _CFG) is None

    def test_a_mask_that_covers_most_of_the_picture_is_not_trusted(self) -> None:
        strict = CourtTrackingConfig(overlay_max_fraction=0.05)
        assert static_overlay_mask(_clip(list(range(0, 72, 3))), strict) is None

    def test_the_mask_is_deterministic_and_leaves_the_frames_alone(self) -> None:
        grays = _clip(list(range(0, 72, 3)))
        before = [g.copy() for g in grays]
        first, second = static_overlay_mask(grays, _CFG), static_overlay_mask(grays, _CFG)
        assert first is not None and np.array_equal(first, second)
        assert all(np.array_equal(a, b) for a, b in zip(grays, before, strict=True))
