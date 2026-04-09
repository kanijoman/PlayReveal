"""Regression tests for calibration bugs fixed in the April-2026 patch.

Each test documents the exact bug, its symptom, and the assertion that
confirms the fix holds.  Marker: pytest.mark.regression.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.api.routers.calibration import (
    _build_bird_eye_preview,
    _compute_reprojection_error,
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

    def test_estimate_called_exactly_once_per_submit(self) -> None:
        """cv2.findHomography should be invoked once — not twice."""
        points = _make_control_points()
        call_count = 0

        real_find_homography = __import__("cv2").findHomography

        def counting_find_homography(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return real_find_homography(*args, **kwargs)

        with patch("cv2.findHomography", side_effect=counting_find_homography):
            estimator = CourtHomographyEstimator(points)
            homography = estimator.estimate()          # 1st (and only) call
            _compute_reprojection_error(points, homography)

        assert call_count == 1, (
            f"cv2.findHomography was called {call_count} times; "
            "expected exactly 1 (pre-computed homography must be reused)"
        )

    def test_reprojection_error_is_finite_and_non_negative(self) -> None:
        points = _make_control_points()
        homography = _make_homography(points)
        error = _compute_reprojection_error(points, homography)
        assert np.isfinite(error)
        assert error >= 0.0

    def test_reprojection_error_for_perfect_corners_is_small(self) -> None:
        """For a well-conditioned homography the error should be < 0.5 m."""
        points = _make_control_points()
        homography = _make_homography(points)
        error = _compute_reprojection_error(points, homography)
        assert error < 0.5, f"Reprojection error {error:.4f} m is unexpectedly large"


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
                _patch("playreveal.api.routers.games._save_video"),
                _patch(
                    "playreveal.config.Phase1Config.game_dir",
                    return_value=dest_path.parent,
                ),
            ):
                resp = await api_client.post(
                    "/games",
                    data={"name": "Regression test", "analyzed_team": "BOTH"},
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
# Bug 5 — _sample_jersey_colors always returned [0, 0, 0] because sklearn
#          cannot be imported (numpy/pandas binary ABI mismatch in this env)
#
# Symptom: importing sklearn.cluster.KMeans raises
#   ValueError: numpy.dtype size changed, may indicate binary incompatibility.
#   The except-clause in _sample_jersey_colors silently caught it and fell
#   back to [[0,0,0]]*n_clusters every time.
#
# Fix: extracted _kmeans_numpy() which implements K-means purely with numpy
#   (no sklearn dependency) and called it from _sample_jersey_colors.
# ---------------------------------------------------------------------------


class TestKmeansNumpyColorClustering:
    """Bug 5: numpy-only K-means must produce non-zero centroids from coloured pixels."""

    def _make_hsv_pixels(self) -> np.ndarray:
        """Three clearly-separated colour blobs in HSV space."""
        rng = np.random.default_rng(0)
        blobs = [
            rng.normal([10.0, 200.0, 180.0], [3.0, 10.0, 10.0], (200, 3)),   # reddish
            rng.normal([60.0, 200.0, 200.0], [3.0, 10.0, 10.0], (200, 3)),   # yellow-green
            rng.normal([120.0, 200.0, 200.0], [3.0, 10.0, 10.0], (200, 3)),  # blue
        ]
        return np.clip(np.vstack(blobs), 0, 255).astype(np.float32)

    def test_kmeans_numpy_returns_three_centroids(self) -> None:
        from playreveal.api.routers.teams import _kmeans_numpy

        pixels = self._make_hsv_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)

        assert centers.shape == (3, 3), f"Expected (3, 3), got {centers.shape}"

    def test_kmeans_numpy_centroids_are_non_zero(self) -> None:
        from playreveal.api.routers.teams import _kmeans_numpy

        pixels = self._make_hsv_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)

        for i, c in enumerate(centers):
            assert c.sum() > 0, f"Centroid {i} is all zeros: {c}"

    def test_kmeans_numpy_centroids_near_known_blobs(self) -> None:
        """Each centroid should be within 15 HSV units of one of the true centres."""
        from playreveal.api.routers.teams import _kmeans_numpy

        true_centres = np.array([
            [10.0, 200.0, 180.0],
            [60.0, 200.0, 200.0],
            [120.0, 200.0, 200.0],
        ])
        pixels = self._make_hsv_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)

        matched = set()
        for c in centers:
            dists = np.linalg.norm(true_centres - c, axis=1)
            best = int(np.argmin(dists))
            assert dists[best] < 15.0, (
                f"Centroid {c} is {dists[best]:.1f} units from nearest true centre"
            )
            matched.add(best)
        assert len(matched) == 3, f"Not all true clusters were recovered: {matched}"


# ---------------------------------------------------------------------------
# Bug 4 — GET /games/{id} returned 500 when team colour clusters existed
#
# Symptom: _build_cluster_response in games.py passed cluster.dominant_color_hsv
#   (a raw JSON string '[0.0, 0.0, 0.0]' from the DB column) directly to
#   TeamClusterResponse, whose Pydantic schema expects list[float].
#   Pydantic raised a ValidationError → FastAPI returned 500 → the frontend
#   showed "Partido no encontrado" instead of the game detail page.
#
# Fix: added _parse_hsv() in games.py and call it inside
#   _build_cluster_response, mirroring what teams.py already did.
# ---------------------------------------------------------------------------


class TestGameDetailWithClustersReturns200:
    """Bug 4: GET /games/{id} must be 200 even when colour clusters are present."""

    def test_game_detail_with_clusters_is_200(self, sample_config, api_client) -> None:
        import asyncio
        from unittest.mock import patch as _patch

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "g4" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            with (
                _patch("playreveal.api.routers.games._save_video"),
                _patch(
                    "playreveal.config.Phase1Config.game_dir",
                    return_value=dest_path.parent,
                ),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "Regression test – bug 4", "analyzed_team": "BOTH"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]

            # Create clusters via the extract endpoint (mock actual video I/O).
            with _patch(
                "playreveal.api.routers.teams._extract_colors_with_detection",
                return_value=[
                    [10.0, 200.0, 180.0],
                    [20.0, 150.0, 200.0],
                    [5.0, 100.0, 220.0],
                ],
            ):
                extract_resp = await api_client.post(f"/games/{game_id}/teams/extract")
                assert extract_resp.status_code == 202, extract_resp.text
                # Poll until background task completes.
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)

            # This call used to return 500 before the fix.
            detail_resp = await api_client.get(f"/games/{game_id}")
            assert detail_resp.status_code == 200, (
                f"GET /games/{{id}} returned {detail_resp.status_code} "
                f"with clusters present: {detail_resp.text}"
            )
            clusters = detail_resp.json()["team_clusters"]
            assert len(clusters) == 3
            for c in clusters:
                hsv = c["dominant_color_hsv"]
                assert isinstance(hsv, list) and len(hsv) == 3, (
                    f"dominant_color_hsv must be a [H, S, V] list, got {hsv!r}"
                )
                assert all(isinstance(v, int | float) for v in hsv), (
                    f"dominant_color_hsv values must be numeric, got {hsv!r}"
                )

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# Bug 6 — Re-extracting colours replaces stale [0,0,0] clusters
#
# Symptom: POST /extract correctly deletes and recreates clusters, but when
#   _sample_jersey_colors silently returned [[0,0,0],...] (due to sklearn ABI
#   mismatch or an unreadable video), the UI showed the zero clusters and hid
#   the "Extract colours" button (only shown when clusters.length === 0).
#   Users had no way to re-trigger extraction once bad clusters existed.
#
# Backend fix: POST /extract always deletes existing clusters and runs fresh;
#   the endpoint itself was already correct — the failure was in _sample_jersey_colors.
# Frontend fix: add a "Re-extract" button visible even when clusters exist.
#
# This test verifies the backend re-extraction replaces stale zeros with real data.
# ---------------------------------------------------------------------------


class TestReExtractReplacesStaleZeroClusters:
    """Bug 6 – re-calling POST /extract must overwrite stale [0,0,0] clusters."""

    def test_reextract_overwrites_zero_clusters(self, sample_config, api_client) -> None:
        import asyncio
        from unittest.mock import patch as _patch

        async def _run() -> None:
            dummy_video = b"\x00" * 64
            dest_path = sample_config.output_dir / "g6" / "video.mp4"
            dest_path.parent.mkdir(parents=True, exist_ok=True)

            with (
                _patch("playreveal.api.routers.games._save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "Regression test – bug 6", "analyzed_team": "BOTH"},
                    files={"video": ("clip.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]

            # First extraction produces zeros (simulates the old stale-cluster situation).
            with _patch(
                "playreveal.api.routers.teams._extract_colors_with_detection",
                return_value=[[0.0, 0.0, 0.0]] * 3,
            ):
                r1 = await api_client.post(f"/games/{game_id}/teams/extract")
                assert r1.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            clusters1 = (await api_client.get(f"/games/{game_id}/teams")).json()
            for c in clusters1:
                assert c["dominant_color_hsv"] == [0.0, 0.0, 0.0]

            # Second extraction (re-extract) produces real values.
            real_centers = [
                [10.0, 200.0, 180.0],
                [60.0, 180.0, 200.0],
                [120.0, 220.0, 210.0],
            ]
            with _patch(
                "playreveal.api.routers.teams._extract_colors_with_detection",
                return_value=real_centers,
            ):
                r2 = await api_client.post(f"/games/{game_id}/teams/extract")
                assert r2.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            clusters = (await api_client.get(f"/games/{game_id}/teams")).json()
            assert len(clusters) == 3

            returned_centers = [c["dominant_color_hsv"] for c in clusters]
            for rc in returned_centers:
                assert rc != [0.0, 0.0, 0.0], (
                    f"Re-extract must overwrite stale zeros; got {rc!r}"
                )
            # Verify the new values match what _sample_jersey_colors returned
            returned_set = {tuple(round(v, 1) for v in rc) for rc in returned_centers}
            expected_set = {tuple(round(v, 1) for v in c) for c in real_centers}
            assert returned_set == expected_set, (
                f"Re-extracted clusters {returned_set} don't match expected {expected_set}"
            )

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# Bug 7 -- _sample_jersey_colors sampled raw frame pixels (court floor, stands)
#          rather than player bounding boxes, so white/black jerseys never
#          appeared in the clusters.
#
# Symptom: a match with white, red, and black kits produced 3 non-black,
#          non-white centroids -- the HSV thresholds (S>35, V>45) excluded
#          white (low S) and black (low V) entirely.
#
# Fix: replaced _sample_jersey_colors with _extract_colors_with_detection
#      which runs PlayerDetector -> JerseyColorExtractor on sampled frames,
#      clustering only the torso region of detected players/referees.
#      _sample_jersey_colors is kept as fallback when no model is available.
# ---------------------------------------------------------------------------


class TestDetectionBasedColorExtraction:
    """Bug 7: colour extraction must use detected player bboxes, not raw pixels."""

    def test_extract_colors_with_detection_returns_non_zero_centroids(
        self, sample_config
    ) -> None:
        """When PlayerDetector finds players with distinct colours,
        _extract_colors_with_detection must return non-zero HSV centroids."""
        from playreveal.api.routers.teams import _extract_colors_with_detection
        from playreveal.detection.models import (
            BoundingBox,
            Detection,
            DetectionBatch,
            DetectionClass,
        )
        from playreveal.identification.models import JerseyColor, PlayerColorSample

        # Synthetic 720p green frame (court colour -- should NOT appear in output)
        frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame_bgr[:] = (34, 139, 34)  # BGR forest-green

        # Three clearly separated jersey colours (red, white, black)
        colors = [
            JerseyColor(h_mean=0.0, s_mean=220.0, v_mean=200.0, h_std=2.0),   # red
            JerseyColor(h_mean=0.0, s_mean=5.0, v_mean=250.0, h_std=0.0),     # white
            JerseyColor(h_mean=0.0, s_mean=5.0, v_mean=15.0, h_std=0.0),      # black
        ]

        call_count = 0

        def _fake_detect(processed):
            # processed is a Mock whose .source_frame is the original VideoFrame
            src = processed.source_frame
            bbox = BoundingBox(x_min=100, y_min=100, x_max=200, y_max=300)
            det = Detection(
                frame_idx=src.index,
                timestamp_ms=float(src.index * 40),
                bbox=bbox,
                detection_class=DetectionClass.PLAYER,
                confidence=0.9,
            )
            return DetectionBatch(
                frame_idx=src.index, timestamp_ms=float(src.index * 40), detections=[det]
            )

        def _fake_extract_batch(frame, detections):
            nonlocal call_count
            color = colors[call_count % 3]
            call_count += 1
            bbox = detections[0].bbox if detections else BoundingBox(
                x_min=100, y_min=100, x_max=200, y_max=300
            )
            return [PlayerColorSample(track_id=-1, frame_idx=frame.index, bbox=bbox, color=color)]

        progress_values: list[float] = []

        with (
            patch("playreveal.api.routers.teams.VideoReader") as MockVideoReader,  # noqa: N806
            patch("playreveal.api.routers.teams.FramePreprocessor") as MockPreprocessor,  # noqa: N806
            patch("playreveal.api.routers.teams.PlayerDetector") as MockDetector,  # noqa: N806
            patch("playreveal.api.routers.teams.JerseyColorExtractor") as MockExtractor,  # noqa: N806
            patch("playreveal.api.routers.teams.TeamClusterer") as MockClusterer,  # noqa: N806
        ):
            from playreveal.identification.models import TeamClusterResult
            from playreveal.ingestion.video_reader import VideoFrame

            mock_frames = [
                VideoFrame(index=i, timestamp_ms=float(i * 40), bgr=frame_bgr.copy())
                for i in range(30)
            ]
            mock_reader_instance = MagicMock()
            mock_reader_instance.metadata.total_frames = 30
            mock_reader_instance.frames.return_value = iter(mock_frames)
            MockVideoReader.return_value = mock_reader_instance

            # FramePreprocessor.process wraps frame in a Mock with source_frame set
            mock_preprocessor_instance = MagicMock()
            mock_preprocessor_instance.process.side_effect = (
                lambda f: MagicMock(source_frame=f)
            )
            MockPreprocessor.return_value = mock_preprocessor_instance

            mock_detector_instance = MagicMock()
            mock_detector_instance.detect.side_effect = _fake_detect
            MockDetector.return_value = mock_detector_instance

            mock_extractor_instance = MagicMock()
            mock_extractor_instance.extract_batch.side_effect = _fake_extract_batch
            MockExtractor.return_value = mock_extractor_instance

            mock_clusterer_instance = MagicMock()
            mock_clusterer_instance.fit.return_value = TeamClusterResult(
                n_clusters=3,
                cluster_centers=colors,
                assignments=[0, 1, 2],
                inertia=0.1,
            )
            MockClusterer.return_value = mock_clusterer_instance

            result = _extract_colors_with_detection(
                video_path="fake.mp4",
                cfg=sample_config,
                progress_cb=lambda pct: progress_values.append(pct),
            )

        assert len(result) == sample_config.n_team_clusters, (
            f"Expected {sample_config.n_team_clusters} clusters, got {len(result)}"
        )
        for hsv in result:
            assert hsv != [0.0, 0.0, 0.0], (
                f"Detection-based extraction must not produce zero centroids; got {hsv!r}"
            )
        assert len(progress_values) > 0, "progress_cb must be called at least once"
        assert progress_values[-1] == 100.0, "Final progress must be 100.0"

    def test_extract_colors_falls_back_to_pixel_sampling_on_no_detections(
        self, sample_config
    ) -> None:
        """If the detector finds no players in any frame, fall back gracefully
        (returns a list of n_clusters float lists, no exception)."""
        from playreveal.api.routers.teams import _extract_colors_with_detection
        from playreveal.detection.models import DetectionBatch

        frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)

        with (
            patch("playreveal.api.routers.teams.VideoReader") as MockVideoReader,  # noqa: N806
            patch("playreveal.api.routers.teams.FramePreprocessor") as MockPreprocessor,  # noqa: N806
            patch("playreveal.api.routers.teams.PlayerDetector") as MockDetector,  # noqa: N806
            patch("playreveal.api.routers.teams.JerseyColorExtractor"),
            patch(
                "playreveal.api.routers.teams._sample_jersey_colors",
                return_value=[[10.0, 200.0, 180.0], [60.0, 180.0, 200.0], [120.0, 220.0, 210.0]],
            ),
        ):
            from playreveal.ingestion.video_reader import VideoFrame

            mock_frames = [
                VideoFrame(index=i, timestamp_ms=float(i * 40), bgr=frame_bgr)
                for i in range(5)
            ]
            mock_reader_instance = MagicMock()
            mock_reader_instance.metadata.total_frames = 5
            mock_reader_instance.frames.return_value = iter(mock_frames)
            MockVideoReader.return_value = mock_reader_instance

            MockPreprocessor.return_value.process.side_effect = (
                lambda f: MagicMock(source_frame=f)
            )

            mock_detector_instance = MagicMock()
            mock_detector_instance.detect.return_value = DetectionBatch(
                frame_idx=0, timestamp_ms=0.0, detections=[]
            )
            MockDetector.return_value = mock_detector_instance

            result = _extract_colors_with_detection(
                video_path="fake.mp4",
                cfg=sample_config,
                progress_cb=lambda _: None,
            )

        assert len(result) == sample_config.n_team_clusters
        for hsv in result:
            assert isinstance(hsv, list) and len(hsv) == 3
