"""Unit tests for BirdEyeViewRenderer."""

from __future__ import annotations

import numpy as np
import pytest

from playreveal.visualization.bird_eye_view import BirdEyeViewRenderer

pytestmark = pytest.mark.unit


class TestBirdEyeViewRenderer:
    def test_court_template_shape(self) -> None:
        renderer = BirdEyeViewRenderer()
        court = renderer.court_template()
        assert court.ndim == 3
        assert court.shape[2] == 3  # BGR channels
        assert court.dtype == np.uint8

    def test_court_template_has_green_background(self) -> None:
        renderer = BirdEyeViewRenderer()
        court = renderer.court_template()
        # Sample corners — should be green-ish (G channel dominant)
        b, g, r = court[5, 5]
        assert int(g) > int(b)
        assert int(g) > int(r)

    def test_render_returns_correct_shape(self, sample_track_frame, reference_homography) -> None:
        from playreveal.court.coordinates import CourtCoordinateTransformer

        renderer = BirdEyeViewRenderer()
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        result = renderer.render(sample_track_frame, transformer)
        assert result.ndim == 3
        assert result.shape[2] == 3
        assert result.dtype == np.uint8

    def test_render_with_empty_frame_does_not_crash(self, reference_homography) -> None:
        from playreveal.court.coordinates import CourtCoordinateTransformer
        from playreveal.tracking.models import TrackFrame

        renderer = BirdEyeViewRenderer()
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        empty_frame = TrackFrame(snapshots=[], frame_idx=0, timestamp_ms=0.0)
        result = renderer.render(empty_frame, transformer)
        # Should return a plain court template without crashing
        template = renderer.court_template()
        assert result.shape == template.shape


class TestDebugOverlayRenderer:
    """DebugOverlayRenderer must annotate frames without mutating the original."""

    def _make_renderer_and_deps(self, reference_homography):
        from playreveal.court.coordinates import CourtCoordinateTransformer
        from playreveal.visualization.debug_overlay import DebugOverlayRenderer

        renderer = DebugOverlayRenderer()
        transformer = CourtCoordinateTransformer(homography=reference_homography)
        return renderer, transformer

    def test_render_does_not_mutate_original_frame(
        self, sample_track_frame, reference_homography
    ) -> None:
        """render() must return a new array; original frame must be unchanged."""
        renderer, transformer = self._make_renderer_and_deps(reference_homography)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        original_copy = frame.copy()

        renderer.render(frame, sample_track_frame, transformer)

        assert np.array_equal(frame, original_copy), "render() mutated the source frame"

    def test_render_returns_same_shape_as_input(
        self, sample_track_frame, reference_homography
    ) -> None:
        renderer, transformer = self._make_renderer_and_deps(reference_homography)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        result = renderer.render(frame, sample_track_frame, transformer)

        assert result.shape == frame.shape
        assert result.dtype == frame.dtype

    def test_render_with_empty_track_frame_does_not_crash(self, reference_homography) -> None:
        from playreveal.tracking.models import TrackFrame

        renderer, transformer = self._make_renderer_and_deps(reference_homography)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        empty = TrackFrame(snapshots=[], frame_idx=0, timestamp_ms=0.0)

        result = renderer.render(frame, empty, transformer)

        assert result.shape == frame.shape

    def test_render_with_show_ids_false_does_not_crash(
        self, sample_track_frame, reference_homography
    ) -> None:
        from playreveal.visualization.debug_overlay import DebugOverlayRenderer

        renderer = DebugOverlayRenderer(show_ids=False, show_court_coords=False)
        from playreveal.court.coordinates import CourtCoordinateTransformer

        transformer = CourtCoordinateTransformer(homography=reference_homography)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        result = renderer.render(frame, sample_track_frame, transformer)

        assert result.shape == frame.shape

    def test_render_with_confirmed_snapshot_modifies_canvas(
        self, sample_track_frame, reference_homography
    ) -> None:
        """A frame with a confirmed player snapshot must produce a non-zero canvas."""
        renderer, transformer = self._make_renderer_and_deps(reference_homography)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        result = renderer.render(frame, sample_track_frame, transformer)

        # At least one pixel must be non-zero (bbox rectangle drawn)
        assert result.max() > 0, "Canvas is completely black; bounding boxes were not drawn"
