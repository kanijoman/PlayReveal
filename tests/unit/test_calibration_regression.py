"""Regression tests for calibration bugs fixed in the April-2026 patch.

Each test documents the exact bug, its symptom, and the assertion that
confirms the fix holds.  Marker: pytest.mark.regression.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.api.routers.calibration import (
    _CANDIDATE_COUNT,
    _MIN_CANDIDATE_GAP_S,
    _build_bird_eye_preview,
    _candidate_seconds,
)
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.models import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    ControlPoint,
    CourtPoint,
    HomographyMatrix,
)

pytestmark = pytest.mark.regression


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_control_points() -> list[ControlPoint]:
    """Six non-collinear FIBA court corners + centre-line points."""
    pairs = [
        ((100, 100), (0.0, 0.0)),
        ((1180, 100), (28.0, 0.0)),
        ((1180, 620), (28.0, 15.0)),
        ((100, 620), (0.0, 15.0)),
        ((640, 360), (14.0, 7.5)),
        ((640, 100), (14.0, 0.0)),
    ]
    return [
        ControlPoint(pixel_x=px, pixel_y=py, court=CourtPoint(x_m=mx, y_m=my))
        for (px, py), (mx, my) in pairs
    ]


def _make_homography(points: list[ControlPoint]) -> HomographyMatrix:
    return CourtHomographyEstimator(points).estimate()


# ---------------------------------------------------------------------------
# Bug 1 — _compute_reprojection_error called estimate() a second time
#
# Symptom: double call to cv2.findHomography on every submit; a flaky
#   findHomography could succeed the first time (stored) and fail the second
#   (reprojection call) causing an internal 500.
#
# Fix: _compute_reprojection_error now receives the already-computed
#   HomographyMatrix instead of re-running the estimator.
# ---------------------------------------------------------------------------


class TestReprojectionErrorUsesPrecomputedHomography:
    """Bug 1: _compute_reprojection_error must not call estimate() internally."""

    def test_the_full_fit_is_computed_once_per_submit(self) -> None:
        """The homography of all the points is fitted once; the leave-one-out checks use subsets."""
        points = _make_control_points()
        full_fits = 0

        real_find_homography = __import__("cv2").findHomography

        def counting_find_homography(src, *args, **kwargs):
            nonlocal full_fits
            if len(src) == len(points):
                full_fits += 1
            return real_find_homography(src, *args, **kwargs)

        with patch("cv2.findHomography", side_effect=counting_find_homography):
            CourtHomographyEstimator(points).fit()

        assert full_fits == 1, f"the full set was fitted {full_fits} times; expected exactly 1"

    def test_reprojection_error_is_finite_and_non_negative(self) -> None:
        points = _make_control_points()
        error = CourtHomographyEstimator(points).fit().max_error_m
        assert error is not None
        assert np.isfinite(error)
        assert error >= 0.0

    def test_reprojection_error_for_perfect_corners_is_small(self) -> None:
        """For a well-conditioned homography the error should be < 0.5 m."""
        points = _make_control_points()
        error = CourtHomographyEstimator(points).fit().max_error_m
        assert error is not None and error < 0.5, f"Reprojection error {error} m is unexpectedly large"


# ---------------------------------------------------------------------------
# Bug 2 — collinear control points caused a 500 instead of 422
#
# Symptom: cv2.findHomography returns None when points are (nearly) collinear.
#   The original code did not catch the resulting ValueError("… returned None"),
#   so FastAPI converted it to an unhandled 500.
#
# Fix: except Exception now wraps the estimator.estimate() call and raises
#   HTTPException(422) with a human-readable detail.
# ---------------------------------------------------------------------------


class TestCollinearPointsReturn422:
    """Bug 2: collinear or degenerate points must yield 422, not 500."""

    def test_find_homography_returning_none_raises_value_error(self) -> None:
        """When cv2.findHomography returns None, CourtHomographyEstimator
        must raise ValueError (not propagate None silently)."""
        points = _make_control_points()
        estimator = CourtHomographyEstimator(points)

        with patch("cv2.findHomography", return_value=(None, None)):
            with pytest.raises(ValueError, match="returned None"):
                estimator.estimate()

    def test_api_returns_422_when_find_homography_gives_none(
        self, sample_config, api_client
    ) -> None:
        """Bug 2 integration test: when cv2.findHomography returns None the
        endpoint must answer 422, not let an unhandled ValueError produce 500.

        We mock _save_video (file I/O), _extract_frame (video decoding), and
        cv2.findHomography (to force the None case) so the test has no real
        dependencies on disk or GPU.
        """
        import asyncio
        from unittest.mock import patch as _patch

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "g" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            with (
                _patch("playreveal.api.routers.games.save_video"),
                _patch(
                    "playreveal.config.Phase1Config.game_dir",
                    return_value=dest_path.parent,
                ),
            ):
                resp = await api_client.post(
                    "/games",
                    data={"name": "Regression test"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert resp.status_code == 201, resp.text
            game_id = resp.json()["id"]

            # Four valid pixels — but force findHomography to return None
            points = [
                {"pixel_x": 0,    "pixel_y": 0,   "court_x_m": 0.0,  "court_y_m": 0.0},
                {"pixel_x": 1000, "pixel_y": 0,   "court_x_m": 28.0, "court_y_m": 0.0},
                {"pixel_x": 1000, "pixel_y": 600, "court_x_m": 28.0, "court_y_m": 15.0},
                {"pixel_x": 0,    "pixel_y": 600, "court_x_m": 0.0,  "court_y_m": 15.0},
            ]

            with (
                _patch(
                    "playreveal.api.routers.calibration._extract_frame",
                    return_value=np.zeros((100, 200, 3), dtype=np.uint8),
                ),
                _patch("cv2.findHomography", return_value=(None, None)),
            ):
                resp2 = await api_client.post(
                    f"/games/{game_id}/calibration/control-points",
                    json={"points": points},
                )

            assert resp2.status_code == 422, (
                f"Expected 422 when findHomography returns None, "
                f"got {resp2.status_code}: {resp2.text}"
            )
            assert any(
                kw in resp2.json()["detail"]
                for kw in ("Homography", "returned None", "failed")
            )

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# Bug 3 — _build_bird_eye_preview produced a 28×15 px result in a 600×400 canvas
#
# Symptom: the homography H maps pixels → court metres (0–28 m, 0–15 m).
#   Using H directly in cv2.warpPerspective wrote the projected court into the
#   upper-left 28×15 pixel region of a 600×400 output; the rest was black.
#   This made the preview unreadable and could explain mysterious blank previews.
#
# Fix: compose H with a scale matrix  S = diag(width/28, height/15, 1)
#   before calling warpPerspective so the court fills the entire canvas.
# ---------------------------------------------------------------------------


class TestBirdEyePreviewFillsCanvas:
    """Bug 3: the bird's-eye preview must fill the requested canvas size."""

    def test_preview_has_correct_output_size(self, reference_control_points) -> None:
        homography = _make_homography(reference_control_points)
        # A bright frame so we can detect non-black pixels
        frame = np.full((720, 1280, 3), 128, dtype=np.uint8)

        result = _build_bird_eye_preview(frame, homography.matrix, width=600, height=400)

        assert result.shape == (400, 600, 3), (
            f"Expected (400, 600, 3), got {result.shape}"
        )

    def test_preview_court_content_occupies_most_of_canvas(self, reference_control_points) -> None:
        """Before the fix, only the top-left 28×15 px region was non-black.
        After the fix, the warped content should cover >80 % of the canvas."""
        homography = _make_homography(reference_control_points)
        frame = np.full((720, 1280, 3), 200, dtype=np.uint8)  # bright grey

        result = _build_bird_eye_preview(frame, homography.matrix, width=600, height=400)

        total_pixels = result.shape[0] * result.shape[1]
        # Non-black = at least one channel > 10
        non_black = np.count_nonzero(result.max(axis=2) > 10)
        coverage = non_black / total_pixels

        assert coverage > 0.80, (
            f"Bird's-eye preview covers only {coverage:.1%} of the canvas; "
            "the scale matrix fix may not be applied"
        )

    def test_preview_scale_matrix_maps_court_edges_to_canvas_edges(
        self, reference_control_points
    ) -> None:
        """The court corner (28 m, 15 m) should map near pixel (600, 400)
        after applying the composed transform S @ H."""
        homography = _make_homography(reference_control_points)
        width, height_canvas = 600, 400
        scale = np.array(
            [
                [width / COURT_LENGTH_M, 0.0, 0.0],
                [0.0, height_canvas / COURT_WIDTH_M, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        transform = scale @ homography.matrix

        # Bottom-right corner pixel from our reference_control_points is (1180, 620)
        src = np.array([[[1180.0, 620.0]]], dtype=np.float32)
        import cv2
        dst = cv2.perspectiveTransform(src, transform)
        x_out, y_out = float(dst[0][0][0]), float(dst[0][0][1])

        assert 0 <= x_out <= width, f"x_out={x_out:.1f} is outside canvas width {width}"
        assert 0 <= y_out <= height_canvas, f"y_out={y_out:.1f} is outside canvas height {height_canvas}"
        # Should be near bottom-right (allowing generous tolerance)
        assert x_out > width * 0.7, f"x_out={x_out:.1f} too far left; court not filling canvas"
        assert y_out > height_canvas * 0.7, f"y_out={y_out:.1f} too far up; court not filling canvas"


# ---------------------------------------------------------------------------
# BUG-01 — Phase1Pipeline ignored the DB-stored homography matrix
#
# Symptom: analysis always produced court_x=0.0, court_y=0.0 for every track
#   record, even when the user had calibrated the court and a ControlPointSet
#   existed in the database for the game.
#
# Cause: Phase1Pipeline._load_transformer() read from
#   cfg.homography_points_path (a file-based config option) which is always
#   None in the API context — the API never writes a separate homography file.
#
# Fix: Phase1Pipeline.run() now accepts an optional homography_matrix
#   parameter (numpy ndarray).  _load_transformer uses this matrix
#   directly when provided, bypassing the file-path lookup.
#   _run_pipeline_task in analysis.py loads the ControlPointSet for the
#   game being analyzed and passes its deserialized matrix to the pipeline.
# ---------------------------------------------------------------------------


class TestHomographyInjectedIntoPipeline:
    """BUG-01: pipeline must apply the supplied homography_matrix instead of
    producing (0, 0) court coordinates."""

    def test_run_accepts_homography_matrix_kwarg(self) -> None:
        """Phase1Pipeline.run() must accept a homography_matrix keyword argument
        without raising TypeError."""
        import inspect

        from playreveal.pipeline.phase1 import Phase1Pipeline

        sig = inspect.signature(Phase1Pipeline.run)
        assert "homography_matrix" in sig.parameters, (
            "Phase1Pipeline.run() must have a 'homography_matrix' parameter"
        )

    def test_pipeline_places_people_on_the_court_when_matrix_supplied(
        self, sample_config, reference_homography, tmp_path
    ) -> None:
        """End-to-end: with a known homography matrix, whoever is seen has a place on the court."""
        from playreveal.export.track_exporter import read_timeline
        from playreveal.pipeline.phase1 import Phase1Pipeline
        from tests.conftest import fake_box, fake_yolo
        from tests.tables import rows
        from tests.unit.test_video_reader_truncation import make_avi

        somebody = fake_box([200, 90, 220, 140])
        with patch("ultralytics.YOLO", return_value=fake_yolo(lambda _number: [somebody])):
            result = Phase1Pipeline(sample_config).run(
                make_avi(tmp_path / "game.avi"), homography_matrix=reference_homography.matrix
            )

        assert result.success, f"Pipeline failed: {result.errors}"
        records = rows(read_timeline(result.timeline_path).records)
        assert records, "No track records produced"
        # the feet, at (210, 140), with the court from (100, 100) to (1180, 620)
        x_m, y_m = 110 / 1080 * 28, 40 / 520 * 15
        assert all(r.place == pytest.approx((x_m, y_m), abs=0.05) for r in records)

    def test_analysis_router_passes_homography_from_db(
        self, sample_config, api_client
    ) -> None:
        """Integration: _run_pipeline_task must load the game's ControlPointSet
        and pass its homography_matrix_json to Phase1Pipeline.run()."""
        import asyncio
        from unittest.mock import patch as _patch

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "gbug01" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(dummy_video)

            with (
                _patch("playreveal.api.routers.games.save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-01 homography test"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]

            # Manually insert a ControlPointSet record into the test DB
            # Use the overridden session from the api_client fixture
            with _patch(
                "playreveal.api.routers.calibration._extract_frame",
                return_value=np.zeros((100, 200, 3), dtype=np.uint8),
            ):
                cps_payload = {
                    "points": [
                        {"pixel_x": px, "pixel_y": py, "court_x_m": mx, "court_y_m": my}
                        for (px, py), (mx, my) in [
                            ((100, 100), (0.0, 0.0)),
                            ((1180, 100), (28.0, 0.0)),
                            ((1180, 620), (28.0, 15.0)),
                            ((100, 620), (0.0, 15.0)),
                            ((640, 360), (14.0, 7.5)),
                            ((640, 100), (14.0, 0.0)),
                        ]
                    ]
                }
                cal_resp = await api_client.post(
                    f"/games/{game_id}/calibration/control-points",
                    json=cps_payload,
                )
            assert cal_resp.status_code == 200, cal_resp.text

            # Capture the homography_matrix argument passed to pipeline.run()
            received_matrix: list = []

            def _spy_run(self, video_path, homography_matrix=None, progress_cb=None, output_dir=None):
                received_matrix.append(homography_matrix)

                from playreveal.pipeline.phase1 import Phase1Result
                fake_timeline = dest_path.parent / "timeline.json"
                fake_timeline.write_text("{}", encoding="utf-8")
                return Phase1Result(success=True, timeline_path=fake_timeline)

            from playreveal.pipeline.phase1 import Phase1Pipeline
            with _patch.object(Phase1Pipeline, "run", _spy_run):
                start_resp = await api_client.post(f"/games/{game_id}/analysis/start")
                assert start_resp.status_code == 202, start_resp.text
                # Allow background task to complete
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    s = await api_client.get(f"/games/{game_id}/analysis/status")
                    if s.json()["status"] in ("DONE", "FAILED"):
                        break

            assert len(received_matrix) == 1, (
                "Phase1Pipeline.run was not called, or called multiple times"
            )
            injected = received_matrix[0]
            assert injected is not None, (
                "_run_pipeline_task must pass the DB homography_matrix to "
                "Phase1Pipeline.run(); got None"
            )
            assert hasattr(injected, "shape") and injected.shape == (3, 3), (
                f"Injected matrix must be a 3×3 numpy array, got {type(injected)}"
            )

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# BUG-02 — quality report never reached Report.tsx
#
# Symptom: Report.tsx showed "—" for all quality metrics because
#   AnalysisStatusResponse did not include the quality_report data
#   and there was no dedicated endpoint to serve quality_report.json.
#
# Fix: add GET /games/{id}/analysis/quality-report endpoint that reads
#   game.quality_report_path from the DB and returns the JSON. The frontend
#   Report.tsx uses a separate useQuery to fetch this endpoint.
# ---------------------------------------------------------------------------


class TestQualityReportEndpoint:
    """BUG-02: GET /games/{id}/analysis/quality-report must return the
    quality metrics stored in quality_report.json."""

    def test_quality_report_endpoint_returns_404_when_no_report(
        self, sample_config, api_client
    ) -> None:
        """Before analysis runs, the endpoint must return 404."""
        import asyncio
        from unittest.mock import patch as _patch

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "gbug02a" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            with (
                _patch("playreveal.api.routers.games.save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-02 test no report"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]

            resp = await api_client.get(f"/games/{game_id}/analysis/quality-report")
            assert resp.status_code == 404, (
                f"Expected 404 when no quality report exists, got {resp.status_code}"
            )

        asyncio.get_event_loop().run_until_complete(_run())

    def test_quality_report_endpoint_returns_metrics_after_analysis(
        self, sample_config, api_client
    ) -> None:
        """After analysis completes, GET /analysis/quality-report must return
        the exact quality metrics written to quality_report.json."""
        import asyncio
        import json as _json
        from unittest.mock import patch as _patch

        quality_data = {
            "total_frames": 300,
            "avg_detections_per_frame": 8.5,
            "avg_track_confidence": 0.87,
            "ball_visibility_ratio": 0.62,
            "lost_track_ratio": 0.04,
            "track_id_switch_count": 2,
        }

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "gbug02b" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(dummy_video)

            with (
                _patch("playreveal.api.routers.games.save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-02 test with report"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]

            # Ensure cfg.game_dir(game_id) exists so quality_report.json can be written.
            (sample_config.output_dir / game_id).mkdir(parents=True, exist_ok=True)

            # Write a quality_report.json directly and set quality_report_path in DB
            qr_path = dest_path.parent / "quality_report.json"
            qr_path.write_text(_json.dumps(quality_data), encoding="utf-8")

            # Update the game's quality_report_path directly via the DB

            # We need to update the record in the test DB, not the production one.
            # Use the override that api_client established.
            # Patch _run_pipeline_task to set the path directly.
            from playreveal.pipeline.phase1 import Phase1Pipeline, Phase1Result

            fake_timeline = dest_path.parent / "timeline.json"
            fake_timeline.write_text("{}", encoding="utf-8")

            def _fake_run(self, video_path, homography_matrix=None, progress_cb=None, output_dir=None):
                return Phase1Result(
                    success=True,
                    timeline_path=fake_timeline,
                    quality_report=None,  # triggers the path-write branch via qr_path
                )

            # Instead: set quality_report_path by patching QualityReport writing in router

            from playreveal.metrics.quality import QualityReport as _QRBase  # noqa: N814

            class _FakeQR(_QRBase):
                def model_dump_json(self, **kw) -> str:
                    return _json.dumps(quality_data)

            fake_qr = _FakeQR(
                video_path="fake.mp4",
                total_frames=300,
                avg_detections_per_frame=8.5,
                avg_track_confidence=0.87,
                ball_visibility_ratio=0.62,
                lost_track_ratio=0.04,
                track_id_switch_count=2,
                frames_below_min_players=5,
            )

            def _fake_run_with_qr(self, video_path, homography_matrix=None, progress_cb=None, output_dir=None):
                return Phase1Result(
                    success=True,
                    timeline_path=fake_timeline,
                    quality_report=fake_qr,
                )

            with (
                _patch(
                    "playreveal.api.routers.calibration._extract_frame",
                    return_value=np.zeros((100, 200, 3), dtype=np.uint8),
                ),
            ):
                cps_payload = {
                    "points": [
                        {"pixel_x": px, "pixel_y": py, "court_x_m": mx, "court_y_m": my}
                        for (px, py), (mx, my) in [
                            ((100, 100), (0.0, 0.0)),
                            ((1180, 100), (28.0, 0.0)),
                            ((1180, 620), (28.0, 15.0)),
                            ((100, 620), (0.0, 15.0)),
                            ((640, 360), (14.0, 7.5)),
                            ((640, 100), (14.0, 0.0)),
                        ]
                    ]
                }
                await api_client.post(
                    f"/games/{game_id}/calibration/control-points", json=cps_payload
                )

            with _patch.object(Phase1Pipeline, "run", _fake_run_with_qr):
                start_resp = await api_client.post(f"/games/{game_id}/analysis/start")
                assert start_resp.status_code == 202, start_resp.text
                for _ in range(40):
                    await asyncio.sleep(0.05)
                    s = await api_client.get(f"/games/{game_id}/analysis/status")
                    if s.json()["status"] in ("DONE", "FAILED"):
                        break

            resp = await api_client.get(f"/games/{game_id}/analysis/quality-report")
            assert resp.status_code == 200, (
                f"Expected 200 from quality-report endpoint, got {resp.status_code}: {resp.text}"
            )
            data = resp.json()
            assert data["total_frames"] == 300, f"total_frames mismatch: {data}"
            assert abs(data["avg_detections_per_frame"] - 8.5) < 0.01
            assert data["track_id_switch_count"] == 2

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# Bug: _candidate_seconds returned frames too close together for short videos.
#
# Symptom: for a 60-second video, 6 candidate frames were spaced only ~9 s apart
# and all showed the same court area, making it impossible to select distinct
# calibration landmarks across frames.
#
# Fix: _candidate_seconds enforces _MIN_CANDIDATE_GAP_S (30 s) between
# consecutive timestamps and reduces the candidate count for videos that are
# too short to accommodate the full set at that gap.
# ---------------------------------------------------------------------------


class TestCandidateFramesMinimumGap:
    """_candidate_seconds: gap constraint applies only to long videos; short videos
    always return up to _CANDIDATE_COUNT frames evenly distributed."""

    @staticmethod
    def _make_cap_mock(duration_s: float, fps: float = 25.0) -> MagicMock:
        """Return a mock cv2.VideoCapture that reports the given video duration."""
        import cv2

        total_frames = duration_s * fps
        cap = MagicMock()

        def _get(prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return fps
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return total_frames
            if prop == cv2.CAP_PROP_POS_MSEC:
                return duration_s * 1000.0
            return 0.0

        cap.get.side_effect = _get
        return cap

    def test_short_video_returns_full_candidate_count(self) -> None:
        """Bug: short video (≤2×gap) was returning only 1 candidate frame.
        Fix: gap constraint only applied when video > 2×_MIN_CANDIDATE_GAP_S,
        so short videos always return up to _CANDIDATE_COUNT frames."""
        cap_mock = self._make_cap_mock(60.0)
        with patch("cv2.VideoCapture", return_value=cap_mock):
            secs = _candidate_seconds("fake.mp4")
        assert len(secs) == _CANDIDATE_COUNT, (
            f"Expected {_CANDIDATE_COUNT} candidate frames for a 60 s video, "
            f"got {len(secs)}: {secs}"
        )

    def test_short_video_frames_are_unique_and_in_order(self) -> None:
        """Short video frames must still be unique and monotonically increasing."""
        cap_mock = self._make_cap_mock(30.0)
        with patch("cv2.VideoCapture", return_value=cap_mock):
            secs = _candidate_seconds("fake.mp4")
        assert len(secs) == len(set(secs)), f"Duplicate timestamps: {secs}"
        assert secs == sorted(secs), f"Timestamps not sorted: {secs}"

    def test_long_video_returns_full_count_with_large_gaps(self) -> None:
        """10-minute video: full _CANDIDATE_COUNT frames, all spaced >= _MIN_CANDIDATE_GAP_S apart."""
        cap_mock = self._make_cap_mock(600.0)
        with patch("cv2.VideoCapture", return_value=cap_mock):
            secs = _candidate_seconds("fake.mp4")
        assert len(secs) == _CANDIDATE_COUNT
        for i in range(len(secs) - 1):
            gap = secs[i + 1] - secs[i]
            assert gap >= _MIN_CANDIDATE_GAP_S, (
                f"Gap {gap} s between {secs[i]} s and {secs[i+1]} s is below minimum. "
                f"Full list: {secs}"
            )


# ---------------------------------------------------------------------------
# Calibration profiles CRUD
#
# playreveal/api/routers/calibration_profiles.py had 0 % direct test coverage.
# These tests exercise all three endpoints (GET list, POST save, DELETE) via
# the api_client fixture, using the same async pattern as the rest of this file.
# ---------------------------------------------------------------------------


class TestCalibrationProfilesCRUD:
    """GET/POST/DELETE /calibration-profiles must work end-to-end."""

    async def _create_game_and_calibrate(self, api_client, sample_config) -> str:
        """Helper: create a game and submit valid control points, return game_id."""
        import io

        dummy_video = io.BytesIO(b"\x00" * 64)
        with patch("playreveal.api.routers.games.save_video"):
            resp = await api_client.post(
                "/games",
                data={"name": "profile_test"},
                files={"video": ("clip.mp4", dummy_video, "video/mp4")},
            )
        assert resp.status_code == 201, resp.text
        game_id = resp.json()["id"]

        points = [
            {"pixel_x": 100,  "pixel_y": 100,  "court_x_m": 0.0,  "court_y_m": 0.0},
            {"pixel_x": 1180, "pixel_y": 100,  "court_x_m": 28.0, "court_y_m": 0.0},
            {"pixel_x": 1180, "pixel_y": 620,  "court_x_m": 28.0, "court_y_m": 15.0},
            {"pixel_x": 100,  "pixel_y": 620,  "court_x_m": 0.0,  "court_y_m": 15.0},
            {"pixel_x": 640,  "pixel_y": 360,  "court_x_m": 14.0, "court_y_m": 7.5},
            {"pixel_x": 640,  "pixel_y": 100,  "court_x_m": 14.0, "court_y_m": 0.0},
        ]
        with patch(
            "playreveal.api.routers.calibration._extract_frame",
            return_value=np.zeros((720, 1280, 3), dtype=np.uint8),
        ):
            resp2 = await api_client.post(
                f"/games/{game_id}/calibration/control-points",
                json={"points": points},
            )
        assert resp2.status_code == 200, resp2.text
        return game_id

    def test_list_profiles_returns_empty_list(self, sample_config, api_client) -> None:
        """GET /calibration-profiles on a fresh DB must return 200 + []."""
        import asyncio

        async def _run() -> None:
            resp = await api_client.get("/calibration-profiles")
            assert resp.status_code == 200, resp.text
            assert resp.json() == []

        asyncio.get_event_loop().run_until_complete(_run())

    def test_save_profile_requires_validated_calibration(
        self, sample_config, api_client
    ) -> None:
        """POST /calibration-profiles for a game without calibration must return 422."""
        import asyncio
        import io

        async def _run() -> None:
            dummy_video = io.BytesIO(b"\x00" * 64)
            with patch("playreveal.api.routers.games.save_video"):
                resp = await api_client.post(
                    "/games",
                    data={"name": "nocal"},
                    files={"video": ("v.mp4", dummy_video, "video/mp4")},
                )
            game_id = resp.json()["id"]

            resp2 = await api_client.post(
                "/calibration-profiles",
                json={"game_id": game_id, "name": "My profile"},
            )
            assert resp2.status_code == 422, (
                f"Expected 422 for uncalibrated game, got {resp2.status_code}: {resp2.text}"
            )

        asyncio.get_event_loop().run_until_complete(_run())

    def test_save_profile_success_returns_201(self, sample_config, api_client) -> None:
        """POST /calibration-profiles after valid calibration must return 201 with profile data."""
        import asyncio

        async def _run() -> None:
            game_id = await self._create_game_and_calibrate(api_client, sample_config)

            resp = await api_client.post(
                "/calibration-profiles",
                json={"game_id": game_id, "name": "FIBA court A"},
            )
            assert resp.status_code == 201, resp.text
            body = resp.json()
            assert body["name"] == "FIBA court A"
            assert body["id"] is not None
            assert body["reprojection_error"] >= 0.0

        asyncio.get_event_loop().run_until_complete(_run())

    def test_list_profiles_after_save_returns_one_entry(
        self, sample_config, api_client
    ) -> None:
        import asyncio

        async def _run() -> None:
            game_id = await self._create_game_and_calibrate(api_client, sample_config)
            await api_client.post(
                "/calibration-profiles",
                json={"game_id": game_id, "name": "Arena Norte"},
            )
            resp = await api_client.get("/calibration-profiles")
            assert resp.status_code == 200
            profiles = resp.json()
            assert len(profiles) == 1
            assert profiles[0]["name"] == "Arena Norte"

        asyncio.get_event_loop().run_until_complete(_run())

    def test_delete_profile_returns_204_and_removes_entry(
        self, sample_config, api_client
    ) -> None:
        import asyncio

        async def _run() -> None:
            game_id = await self._create_game_and_calibrate(api_client, sample_config)
            create_resp = await api_client.post(
                "/calibration-profiles",
                json={"game_id": game_id, "name": "To delete"},
            )
            profile_id = create_resp.json()["id"]

            del_resp = await api_client.delete(f"/calibration-profiles/{profile_id}")
            assert del_resp.status_code == 204, del_resp.text

            list_resp = await api_client.get("/calibration-profiles")
            assert list_resp.json() == []

        asyncio.get_event_loop().run_until_complete(_run())

    def test_delete_nonexistent_profile_returns_404(
        self, sample_config, api_client
    ) -> None:
        import asyncio

        async def _run() -> None:
            resp = await api_client.delete("/calibration-profiles/9999")
            assert resp.status_code == 404, resp.text

        asyncio.get_event_loop().run_until_complete(_run())

# ---------------------------------------------------------------------------
# TRACK-02 — ByteTrack threshold tuning
#
# Symptom: track_activation_threshold=0.25 created many noisy tentative
#   tracks; lost_track_buffer=30 (1.2 s) was too short to re-link after
#   occlusions; minimum_matching_threshold=0.3 caused spurious re-assignments.
#   Together they produced ~191 ID switches per 157-frame clip.
#
# Fix: raised thresholds in Phase1Config and wired them through TrackerConfig
#   into sv.ByteTrack so every pipeline run uses the tuned values by default.
#   track_activation_threshold: 0.25 → 0.45
#   tracker_max_age (lost_track_buffer): 30 → 60
#   tracker_matching_threshold (minimum_matching_threshold): 0.3 → 0.4; reinterpreted as a
#   cost 1 - IoU*conf with the library default 0.8 in #96.
# ---------------------------------------------------------------------------


class TestByteTrackThresholdTuning:
    """TRACK-02: tuned ByteTrack thresholds must be encoded in Phase1Config and
    passed through to sv.ByteTrack (tests/unit/test_tracker.py)."""

    def test_track_activation_threshold_default_is_45pct(self) -> None:
        """Phase1Config must expose track_activation_threshold defaulting to 0.45."""
        from playreveal.config import Phase1Config

        cfg = Phase1Config()
        assert hasattr(cfg, "track_activation_threshold"), (
            "Phase1Config is missing field 'track_activation_threshold'"
        )
        assert cfg.track_activation_threshold == 0.45, (
            f"Expected 0.45, got {cfg.track_activation_threshold}"
        )

    def test_lost_track_buffer_default_is_60_frames(self) -> None:
        """tracker_max_age (used as lost_track_buffer) must default to 60."""
        from playreveal.config import Phase1Config

        assert Phase1Config().tracker_max_age == 60, (
            f"Expected 60, got {Phase1Config().tracker_max_age}"
        )

    def test_minimum_matching_threshold_default_is_a_cost(self) -> None:
        """tracker_matching_threshold is ByteTrack's max cost 1 - IoU*conf (library default 0.8)."""
        from playreveal.config import Phase1Config

        assert Phase1Config().tracker_matching_threshold == 0.8

    def test_tracker_config_has_activation_threshold_field(self) -> None:
        """TrackerConfig must include track_activation_threshold so the value
        flows from Phase1Config through to sv.ByteTrack."""
        from playreveal.tracking.tracker import TrackerConfig

        tc = TrackerConfig()
        assert hasattr(tc, "track_activation_threshold"), (
            "TrackerConfig is missing field 'track_activation_threshold'"
        )
        assert tc.track_activation_threshold == 0.45
