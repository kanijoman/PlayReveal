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
