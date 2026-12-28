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
from tests.conftest import force_game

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
# Bug 5 — sample_jersey_colors always returned [0, 0, 0] because sklearn
#          cannot be imported (numpy/pandas binary ABI mismatch in this env)
#
# Symptom: importing sklearn.cluster.KMeans raises
#   ValueError: numpy.dtype size changed, may indicate binary incompatibility.
#   The except-clause in sample_jersey_colors silently caught it and fell
#   back to [[0,0,0]]*n_clusters every time.
#
# Fix: extracted _kmeans_numpy() which implements K-means purely with numpy
#   (no sklearn dependency) and called it from sample_jersey_colors.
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
        from playreveal.utils.numpy_fallbacks import _kmeans_numpy

        pixels = self._make_hsv_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)

        assert centers.shape == (3, 3), f"Expected (3, 3), got {centers.shape}"

    def test_kmeans_numpy_centroids_are_non_zero(self) -> None:
        from playreveal.utils.numpy_fallbacks import _kmeans_numpy

        pixels = self._make_hsv_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)

        for i, c in enumerate(centers):
            assert c.sum() > 0, f"Centroid {i} is all zeros: {c}"

    def test_kmeans_numpy_centroids_near_known_blobs(self) -> None:
        """Each centroid should be within 15 HSV units of one of the true centres."""
        from playreveal.utils.numpy_fallbacks import _kmeans_numpy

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
            force_game(game_id, status="TEAM_ASSIGNMENT")

            # Create clusters via the extract endpoint (mock actual video I/O).
            with _patch(
                "playreveal.api.extraction_task.extract_colors_with_detection",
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
#   sample_jersey_colors silently returned [[0,0,0],...] (due to sklearn ABI
#   mismatch or an unreadable video), the UI showed the zero clusters and hid
#   the "Extract colours" button (only shown when clusters.length === 0).
#   Users had no way to re-trigger extraction once bad clusters existed.
#
# Backend fix: POST /extract always deletes existing clusters and runs fresh;
#   the endpoint itself was already correct — the failure was in sample_jersey_colors.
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
            force_game(game_id, status="TEAM_ASSIGNMENT")

            # First extraction produces zeros (simulates the old stale-cluster situation).
            with _patch(
                "playreveal.api.extraction_task.extract_colors_with_detection",
                return_value=[[0.0, 0.0, 0.0]] * 3,
            ):
                r1 = await api_client.post(f"/games/{game_id}/teams/extract")
                assert r1.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            clusters1 = (await api_client.get(f"/games/{game_id}/teams")).json()["clusters"]
            for c in clusters1:
                assert c["dominant_color_hsv"] == [0.0, 0.0, 0.0]

            # Second extraction (re-extract) produces real values.
            real_centers = [
                [10.0, 200.0, 180.0],
                [60.0, 180.0, 200.0],
                [120.0, 220.0, 210.0],
            ]
            with _patch(
                "playreveal.api.extraction_task.extract_colors_with_detection",
                return_value=real_centers,
            ):
                r2 = await api_client.post(f"/games/{game_id}/teams/extract")
                assert r2.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)
            clusters = (await api_client.get(f"/games/{game_id}/teams")).json()["clusters"]
            assert len(clusters) == 3

            returned_centers = [c["dominant_color_hsv"] for c in clusters]
            for rc in returned_centers:
                assert rc != [0.0, 0.0, 0.0], (
                    f"Re-extract must overwrite stale zeros; got {rc!r}"
                )
            # Verify the new values match what sample_jersey_colors returned
            returned_set = {tuple(round(v, 1) for v in rc) for rc in returned_centers}
            expected_set = {tuple(round(v, 1) for v in c) for c in real_centers}
            assert returned_set == expected_set, (
                f"Re-extracted clusters {returned_set} don't match expected {expected_set}"
            )

        asyncio.get_event_loop().run_until_complete(_run())


# ---------------------------------------------------------------------------
# Bug 7 -- sample_jersey_colors sampled raw frame pixels (court floor, stands)
#          rather than player bounding boxes, so white/black jerseys never
#          appeared in the clusters.
#
# Symptom: a match with white, red, and black kits produced 3 non-black,
#          non-white centroids -- the HSV thresholds (S>35, V>45) excluded
#          white (low S) and black (low V) entirely.
#
# Fix: replaced sample_jersey_colors with extract_colors_with_detection
#      which runs PlayerDetector -> JerseyColorExtractor on sampled frames,
#      clustering only the torso region of detected players/referees.
#      sample_jersey_colors is kept as fallback when no model is available.
# ---------------------------------------------------------------------------


class TestDetectionBasedColorExtraction:
    """Bug 7: colour extraction must use detected player bboxes, not raw pixels."""

    def test_extract_colors_with_detection_returns_non_zero_centroids(
        self, sample_config
    ) -> None:
        """When PlayerDetector finds players with distinct colours,
        extract_colors_with_detection must return non-zero HSV centroids."""
        from playreveal.detection.models import (
            BoundingBox,
            Detection,
            DetectionBatch,
            DetectionClass,
        )
        from playreveal.identification.models import JerseyColor, PlayerColorSample
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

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

        import cv2

        cap_mock = MagicMock()

        def _cap_get(prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 30.0
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            return 0.0

        cap_mock.get.side_effect = _cap_get
        cap_mock.set.return_value = True
        cap_mock.read.return_value = (True, frame_bgr.copy())

        with (
            patch("cv2.VideoCapture", return_value=cap_mock),
            patch("playreveal.pipeline.color_extraction.FramePreprocessor") as MockPreprocessor,  # noqa: N806
            patch("playreveal.detection.factory.PlayerDetector") as MockDetector,  # noqa: N806
            patch("playreveal.pipeline.color_extraction.JerseyColorExtractor") as MockExtractor,  # noqa: N806
            patch("playreveal.pipeline.color_extraction.TeamClusterer") as MockClusterer,  # noqa: N806
        ):
            from playreveal.identification.models import TeamClusterResult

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

            result = extract_colors_with_detection(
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
        from playreveal.detection.models import DetectionBatch
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

        frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)

        import cv2

        cap_mock2 = MagicMock()

        def _cap_get2(prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 5.0
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            return 0.0

        cap_mock2.get.side_effect = _cap_get2
        cap_mock2.set.return_value = True
        cap_mock2.read.return_value = (True, frame_bgr.copy())

        with (
            patch("cv2.VideoCapture", return_value=cap_mock2),
            patch("playreveal.pipeline.color_extraction.FramePreprocessor") as MockPreprocessor,  # noqa: N806
            patch("playreveal.detection.factory.PlayerDetector") as MockDetector,  # noqa: N806
            patch("playreveal.pipeline.color_extraction.JerseyColorExtractor"),
            patch(
                "playreveal.pipeline.color_extraction.sample_jersey_colors",
                return_value=[[10.0, 200.0, 180.0], [60.0, 180.0, 200.0], [120.0, 220.0, 210.0]],
            ),
        ):

            MockPreprocessor.return_value.process.side_effect = (
                lambda f: MagicMock(source_frame=f)
            )

            mock_detector_instance = MagicMock()
            mock_detector_instance.detect.return_value = DetectionBatch(
                frame_idx=0, timestamp_ms=0.0, detections=[]
            )
            MockDetector.return_value = mock_detector_instance

            result = extract_colors_with_detection(
                video_path="fake.mp4",
                cfg=sample_config,
                progress_cb=lambda _: None,
            )

        assert len(result) == sample_config.n_team_clusters
        for hsv in result:
            assert isinstance(hsv, list) and len(hsv) == 3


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

            with (
                _patch("playreveal.api.routers.games._save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-01 homography test", "analyzed_team": "BOTH"},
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

            with (
                _patch(
                    "playreveal.api.extraction_task.extract_colors_with_detection",
                    return_value=[[10.0, 200.0, 180.0], [20.0, 150.0, 200.0], [5.0, 100.0, 220.0]],
                ),
            ):
                extract_resp = await api_client.post(f"/games/{game_id}/teams/extract")
                assert extract_resp.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)

                run_id = (await api_client.get(f"/games/{game_id}/teams")).json()["extraction_run_id"]
                assign_resp = await api_client.post(
                    f"/games/{game_id}/teams/assign",
                    json={"extraction_run_id": run_id, "assignments": [
                        {"cluster_index": 0, "label": "TEAM_A"},
                        {"cluster_index": 1, "label": "TEAM_B"},
                        {"cluster_index": 2, "label": "REFEREE"},
                    ]},
                )
                assert assign_resp.status_code == 200, assign_resp.text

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
                _patch("playreveal.api.routers.games._save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-02 test no report", "analyzed_team": "BOTH"},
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

            with (
                _patch("playreveal.api.routers.games._save_video"),
                _patch("playreveal.config.Phase1Config.game_dir", return_value=dest_path.parent),
            ):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "BUG-02 test with report", "analyzed_team": "BOTH"},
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
                    "playreveal.api.extraction_task.extract_colors_with_detection",
                    return_value=[[10.0, 200.0, 180.0], [20.0, 150.0, 200.0], [5.0, 100.0, 220.0]],
                ),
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

                extract_resp = await api_client.post(f"/games/{game_id}/teams/extract")
                assert extract_resp.status_code == 202
                for _ in range(40):
                    s = await api_client.get(f"/games/{game_id}/teams/extract-status")
                    if s.json()["extraction_status"] in ("DONE", "ERROR"):
                        break
                    await asyncio.sleep(0.1)

                run_id = (await api_client.get(f"/games/{game_id}/teams")).json()["extraction_run_id"]
                await api_client.post(
                    f"/games/{game_id}/teams/assign",
                    json={"extraction_run_id": run_id, "assignments": [
                        {"cluster_index": 0, "label": "TEAM_A"},
                        {"cluster_index": 1, "label": "TEAM_B"},
                        {"cluster_index": 2, "label": "REFEREE"},
                    ]},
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
# Bug: color extraction froze at 4% on a 160-frame test video.
#
# Symptom A: With total_frames=160 and color_sample_frames=150, sample_every=1
#   → YOLO ran on every single frame; at ~2-3 s/frame CPU = 6-7 min total.
# Symptom B: extract_colors_with_detection used VideoReader.frames() which
#   decodes every frame sequentially even when sample_every=900 (long videos).
# Symptom C: Chromatic-jersey path in _dominant_hsv() ran KMeans(k=2) per crop
#   (up to 2 400 fits per extraction run).
# Symptom D: No way to cancel a running extraction without restarting the server.
#
# Fix A: compute_n_samples() caps samples at max(20, total_frames//2).
# Fix B: Refactored to seek directly to target frame indices via cv2.VideoCapture.
# Fix C: Replaced KMeans with saturation-weighted median (pure numpy, O(N)).
# Fix D: Added extraction_cancel_requested flag + POST /teams/extract-cancel endpoint.
# ---------------------------------------------------------------------------


class TestColorSampleFramesCapped:
    """compute_n_samples must never request more than half the video frames."""

    def test_short_video_caps_samples(self) -> None:
        """160-frame video with color_sample_frames=150 must yield n_samples <= 80."""
        from playreveal.pipeline.color_extraction import compute_n_samples

        n = compute_n_samples(total_frames=160, color_sample_frames=150)
        assert n <= 80, (
            f"compute_n_samples(160, 150) = {n}; expected <= 80 (half of total_frames)"
        )

    def test_short_video_respects_min_of_20(self) -> None:
        """Very short video (30 frames) must still return at least 20 samples."""
        from playreveal.pipeline.color_extraction import compute_n_samples

        n = compute_n_samples(total_frames=30, color_sample_frames=150)
        assert n >= 20, f"n_samples={n} is below the minimum of 20"

    def test_long_video_uses_config_cap(self) -> None:
        """Long video (10 000 frames) must not exceed color_sample_frames."""
        from playreveal.pipeline.color_extraction import compute_n_samples

        n = compute_n_samples(total_frames=10_000, color_sample_frames=150)
        assert n <= 150, f"n_samples={n} exceeds color_sample_frames=150"

    def test_unknown_length_returns_config_value(self) -> None:
        """total_frames=0 (unknown container) must pass through config value unchanged."""
        from playreveal.pipeline.color_extraction import compute_n_samples

        n = compute_n_samples(total_frames=0, color_sample_frames=150)
        assert n == 150


class TestColorExtractionSeekBased:
    """extract_colors_with_detection must seek to target frames, not iterate sequentially.

    Before fix: VideoReader.frames() was used, decoding every frame even when
    sample_every=900. After fix: cv2.VideoCapture.set(POS_FRAMES) jumps directly.
    """

    @staticmethod
    def _blank_frame() -> np.ndarray:
        return np.zeros((72, 128, 3), dtype=np.uint8)

    @staticmethod
    def _make_cap_mock(total_frames: int = 160, fps: float = 25.0) -> MagicMock:
        import cv2

        cap = MagicMock()

        def _get(prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(total_frames)
            if prop == cv2.CAP_PROP_FPS:
                return fps
            return 0.0

        cap.get.side_effect = _get
        cap.set.return_value = True
        cap.read.return_value = (True, np.zeros((72, 128, 3), dtype=np.uint8))
        return cap

    def test_video_reader_not_used_in_extraction(self) -> None:
        """After fix, VideoReader must not be instantiated inside extract_colors_with_detection."""

        from playreveal.config import Phase1Config
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

        cfg = Phase1Config(color_sample_frames=150, detector_backend="yolo")  # the one faked below
        cap_mock = self._make_cap_mock(160)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("playreveal.detection.factory.PlayerDetector") as MockDet:  # noqa: N806
                mock_det = MagicMock()
                mock_det.detect.return_value.players.return_value = []
                mock_det.detect.return_value.referees.return_value = []
                MockDet.return_value = mock_det
                # Blank frames have no colour: the pixel-sampling fallback is not under test here.
                with patch(
                    "playreveal.pipeline.color_extraction.sample_jersey_colors",
                    return_value=[[10.0, 200.0, 180.0]] * 3,
                ):
                    extract_colors_with_detection("fake.mp4", cfg, lambda _: None)

        import playreveal.pipeline.color_extraction as _teams_mod
        assert not hasattr(_teams_mod, "VideoReader"), (
            "VideoReader must not be importable from the teams router; "
            "seek-based extraction must use cv2.VideoCapture directly"
        )

    def test_read_called_at_most_n_samples_times(self) -> None:
        """cap.read() must be called at most n_samples times, not total_frames times."""

        from playreveal.config import Phase1Config
        from playreveal.pipeline.color_extraction import (
            compute_n_samples,
            extract_colors_with_detection,
        )

        cfg = Phase1Config(color_sample_frames=150, detector_backend="yolo")  # the one faked below
        total_frames = 160
        cap_mock = self._make_cap_mock(total_frames)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("playreveal.detection.factory.PlayerDetector") as MockDet:  # noqa: N806
                mock_det = MagicMock()
                mock_det.detect.return_value.players.return_value = []
                mock_det.detect.return_value.referees.return_value = []
                MockDet.return_value = mock_det
                # Patch the fallback so it doesn't trigger extra cap.read() calls
                with patch(
                    "playreveal.pipeline.color_extraction.sample_jersey_colors",
                    return_value=[[10.0, 200.0, 180.0]] * 3,
                ):
                    extract_colors_with_detection("fake.mp4", cfg, lambda _: None)

        expected_max = compute_n_samples(total_frames, cfg.color_sample_frames)
        assert cap_mock.read.call_count <= expected_max, (
            f"cap.read() called {cap_mock.read.call_count} times; "
            f"expected at most {expected_max} for a {total_frames}-frame video"
        )

    def test_seeks_to_target_indices(self) -> None:
        """cap.set(CAP_PROP_POS_FRAMES, ...) must be called for every target frame."""
        import cv2

        from playreveal.config import Phase1Config
        from playreveal.pipeline.color_extraction import extract_colors_with_detection

        cfg = Phase1Config(color_sample_frames=150, detector_backend="yolo")  # the one faked below
        cap_mock = self._make_cap_mock(160)

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("playreveal.detection.factory.PlayerDetector") as MockDet:  # noqa: N806
                mock_det = MagicMock()
                mock_det.detect.return_value.players.return_value = []
                mock_det.detect.return_value.referees.return_value = []
                MockDet.return_value = mock_det
                # Blank frames have no colour: the pixel-sampling fallback is not under test here.
                with patch(
                    "playreveal.pipeline.color_extraction.sample_jersey_colors",
                    return_value=[[10.0, 200.0, 180.0]] * 3,
                ):
                    extract_colors_with_detection("fake.mp4", cfg, lambda _: None)

        pos_frame_sets = [
            c for c in cap_mock.set.call_args_list
            if len(c[0]) >= 1 and c[0][0] == cv2.CAP_PROP_POS_FRAMES
        ]
        assert len(pos_frame_sets) > 0, (
            "cap.set(CAP_PROP_POS_FRAMES, ...) was never called — "
            "seek-based extraction must jump directly to target frame indices"
        )


class TestDominantHSVNoKMeans:
    """_dominant_hsv must not call KMeans for chromatic regions after fix.

    Before fix: KMeans(k=2, n_init=3) was called for every player crop whose
    jersey fell into Priority-3 (chromatic/coloured). With ~2 400 crops per
    extraction run this dominated CPU time.

    After fix: top-50%-by-saturation weighted median replaces KMeans entirely.
    """

    @staticmethod
    def _chromatic_region() -> np.ndarray:
        """Return a small BGR region with high-saturation blue pixels (coloured jersey)."""
        # Pure blue in BGR → HSV H≈120, S≈255, V≈255 (high saturation, chromatic)
        return np.full((20, 10, 3), [255, 0, 0], dtype=np.uint8)

    def test_priority3_does_not_use_sklearn_kmeans(self) -> None:
        """Chromatic region must return a JerseyColor without instantiating KMeans."""
        from playreveal.identification.color_extractor import JerseyColorExtractor

        extractor = JerseyColorExtractor()
        region = self._chromatic_region()

        with patch("sklearn.cluster.KMeans") as MockKMeans:  # noqa: N806
            result = extractor._dominant_hsv(region)

        assert MockKMeans.call_count == 0, (
            f"sklearn.cluster.KMeans was instantiated {MockKMeans.call_count} time(s); "
            "priority-3 color extraction must use pure-numpy weighted median"
        )
        # Result must be a valid JerseyColor
        from playreveal.identification.models import JerseyColor
        assert isinstance(result, JerseyColor)
        assert 0.0 <= result.s_mean <= 255.0

    def test_priority1_white_still_works(self) -> None:
        """Priority-1 (white jersey) must still function after the refactor."""
        from playreveal.identification.color_extractor import JerseyColorExtractor

        extractor = JerseyColorExtractor()
        # Pure white in BGR
        white_region = np.full((20, 10, 3), [255, 255, 255], dtype=np.uint8)
        result = extractor._dominant_hsv(white_region)
        from playreveal.identification.models import JerseyColor
        assert isinstance(result, JerseyColor)
        assert result.v_mean > 180, "White jersey must have high V value"


class TestCancelExtraction:
    """POST /games/{id}/teams/extract-cancel must set flag and background task must respect it.

    Before fix: no cancel endpoint existed; the only way to stop extraction was
    to restart the server, forcing users to wait for the full pipeline.

    After fix: endpoint sets extraction_cancel_requested=True; the background
    task checks the flag every 10 frames and exits with status='CANCELLED'.
    """

    def test_cancel_endpoint_returns_200_and_sets_flag(self, api_client) -> None:
        """POST /teams/extract-cancel must return 200 and set extraction_cancel_requested."""
        import asyncio
        import io

        async def _run() -> None:
            dummy_video = io.BytesIO(b"\x00" * 1024)
            with patch("playreveal.api.routers.games._save_video"):
                create_resp = await api_client.post(
                    "/games",
                    data={"name": "cancel_test", "analyzed_team": "BOTH"},
                    files={"video": ("test.mp4", dummy_video, "video/mp4")},
                )
            assert create_resp.status_code == 201, create_resp.text
            game_id = create_resp.json()["id"]
            force_game(game_id, extraction_status="RUNNING")

            resp = await api_client.post(f"/games/{game_id}/teams/extract-cancel")
            assert resp.status_code == 200, (
                f"Expected 200 from extract-cancel, got {resp.status_code}: {resp.text}"
            )

            # Verify flag in DB
            from playreveal.db.session import SessionLocal
            with SessionLocal() as _s:
                from playreveal.db.models import GameSession
                game = _s.get(GameSession, game_id)
                assert game is not None
                assert game.extraction_cancel_requested is True, (
                    "extraction_cancel_requested must be True after cancel endpoint"
                )

        asyncio.get_event_loop().run_until_complete(_run())

    def test_extraction_stops_when_cancel_callable_returns_true(self) -> None:
        """extract_colors_with_detection must raise ExtractionCancelledError when cancel_check() is True."""
        import cv2
        import pytest

        from playreveal.config import Phase1Config
        from playreveal.pipeline.color_extraction import (
            ExtractionCancelledError,
            extract_colors_with_detection,
        )

        cfg = Phase1Config(color_sample_frames=150, detector_backend="yolo")  # the one faked below

        cap_mock = MagicMock()

        def _get(prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 160.0
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            return 0.0

        cap_mock.get.side_effect = _get
        cap_mock.set.return_value = True
        cap_mock.read.return_value = (True, np.zeros((72, 128, 3), dtype=np.uint8))

        with patch("cv2.VideoCapture", return_value=cap_mock):
            with patch("playreveal.detection.factory.PlayerDetector") as MockDet:  # noqa: N806
                mock_det = MagicMock()
                mock_det.detect.return_value.players.return_value = []
                mock_det.detect.return_value.referees.return_value = []
                MockDet.return_value = mock_det
                with pytest.raises(ExtractionCancelledError):
                    extract_colors_with_detection(
                        "fake.mp4",
                        cfg,
                        lambda _: None,
                        cancel_check=lambda: True,  # always cancel
                    )


# ---------------------------------------------------------------------------
# DRY-02 — _kmeans_numpy must live in playreveal.utils.numpy_fallbacks
#
# Symptom: _kmeans_numpy was defined inline in playreveal/api/routers/teams.py,
#   a router module, mixing business-logic utilities with HTTP handling.
#   Any module that needed k-means fallback had to either duplicate the code
#   or import from the router (wrong dependency direction).
#
# Fix: move _kmeans_numpy to playreveal/utils/numpy_fallbacks.py and import
#   it from there in teams.py.  The router retains backward compatibility
#   because its namespace still exposes the name via the import.
# ---------------------------------------------------------------------------


class TestKmeansNumpyInUtils:
    """DRY-02: _kmeans_numpy must be importable from playreveal.utils.numpy_fallbacks."""

    def _make_pixels(self) -> np.ndarray:
        rng = np.random.default_rng(7)
        return np.clip(
            np.vstack([
                rng.normal([20.0, 200.0, 180.0], 3.0, (100, 3)),
                rng.normal([80.0, 200.0, 200.0], 3.0, (100, 3)),
                rng.normal([140.0, 200.0, 200.0], 3.0, (100, 3)),
            ]),
            0,
            255,
        ).astype(np.float32)

    def test_importable_from_utils(self) -> None:
        """_kmeans_numpy must be importable from playreveal.utils.numpy_fallbacks, not only from teams."""
        from playreveal.utils.numpy_fallbacks import _kmeans_numpy  # noqa: PLC2701

        pixels = self._make_pixels()
        centers = _kmeans_numpy(pixels, n_clusters=3)
        assert centers.shape == (3, 3)

    def test_utils_and_router_refer_to_same_function(self) -> None:
        """teams._kmeans_numpy must be the same object as utils._kmeans_numpy after refactor."""
        from playreveal.pipeline.color_extraction import _kmeans_numpy as teams_fn
        from playreveal.utils.numpy_fallbacks import _kmeans_numpy as utils_fn

        assert teams_fn is utils_fn, (
            "_kmeans_numpy in teams.py must be imported from utils, not a separate definition"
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
        with patch("playreveal.api.routers.games._save_video"):
            resp = await api_client.post(
                "/games",
                data={"name": "profile_test", "analyzed_team": "BOTH"},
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
            with patch("playreveal.api.routers.games._save_video"):
                resp = await api_client.post(
                    "/games",
                    data={"name": "nocal", "analyzed_team": "BOTH"},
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
