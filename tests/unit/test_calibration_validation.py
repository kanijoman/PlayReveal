"""A manual calibration says whether it can be trusted, and the backend decides (#123).

Four clicked points always fit exactly, so the error measured on the points of the fit is 0 by
construction: a mis-click passed as "Excelente". The fit now runs RANSAC on the clicks (a click
that disagrees with the rest is an outlier) and validates by leaving each point out in turn and
predicting it from the others. With fewer than five points nothing is verifiable.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import numpy as np
import pytest

from playreveal.config import CalibrationConfig
from playreveal.court.homography import CourtHomographyEstimator
from playreveal.court.landmarks import COURT_LANDMARKS
from playreveal.court.models import ControlPoint, CourtPoint

pytestmark = pytest.mark.unit

# A synthetic camera: court metres → pixels, with a little perspective. 40 px per metre.
_COURT_TO_PIXEL = np.array([[40.0, 3.0, 120.0], [-2.0, -30.0, 640.0], [0.0002, 0.0001, 1.0]])
_LANDMARK = {lm.id: lm for lm in COURT_LANDMARKS}
_SIX = ("c_bl", "c_br", "c_tr", "c_tl", "ft_l_c", "ft_r_c")
_FOUR = ("c_bl", "c_br", "c_tr", "c_tl")
_MIS_CLICK_PX = 120  # 3 m on the court


def _clicks(ids: tuple[str, ...]) -> list[ControlPoint]:
    points: list[ControlPoint] = []
    for lm_id in ids:
        lm = _LANDMARK[lm_id]
        px, py, w = _COURT_TO_PIXEL @ np.array([lm.x_m, lm.y_m, 1.0])
        points.append(ControlPoint(
            pixel_x=round(px / w), pixel_y=round(py / w),
            court=CourtPoint(x_m=lm.x_m, y_m=lm.y_m),
        ))
    return points


def _mis_clicked(points: list[ControlPoint], index: int) -> list[ControlPoint]:
    bad = points[index]
    moved = bad.model_copy(update={"pixel_x": bad.pixel_x + _MIS_CLICK_PX})
    return [*points[:index], moved, *points[index + 1:]]


class TestTheFitFlagsAMisClick:
    def test_the_clicked_point_that_disagrees_is_an_outlier_regression(self) -> None:
        """Symptom: cv2.findHomography with a 5 m threshold in court metres kept a click 3 m off."""
        points = _mis_clicked(_clicks(_SIX), index=2)
        fit = CourtHomographyEstimator(points, CalibrationConfig()).fit()
        assert fit.inliers == (True, True, False, True, True, True)

    def test_a_fit_with_a_mis_click_is_not_validated_regression(self) -> None:
        """Symptom: a calibration with one point 3 m off was validated as excellent."""
        points = _mis_clicked(_clicks(_SIX), index=2)
        fit = CourtHomographyEstimator(points, CalibrationConfig()).fit()
        assert fit.validated is False
        assert fit.max_error_m is not None and fit.max_error_m > 0.5


class TestHowMuchTheCalibrationCanBeVerified:
    def test_four_points_are_not_verifiable_regression(self) -> None:
        """Symptom: with four points the error was 0.000 m whatever the clicks, and it was validated."""
        fit = CourtHomographyEstimator(_clicks(_FOUR), CalibrationConfig()).fit()
        assert fit.max_error_m is None
        assert fit.validated is False

    def test_clean_clicks_are_validated_with_a_small_error(self) -> None:
        fit = CourtHomographyEstimator(_clicks(_SIX), CalibrationConfig()).fit()
        assert fit.validated is True
        assert fit.max_error_m is not None and fit.max_error_m < 0.05
        assert all(fit.inliers)

    def test_the_validation_threshold_comes_from_the_config(self) -> None:
        """Symptom: the threshold lived as a magic number in the web; the backend now reads it."""
        strict = CalibrationConfig(max_leave_one_out_error_m=0.001)
        fit = CourtHomographyEstimator(_clicks(_SIX), strict).fit()
        assert fit.validated is False


def _payload(points: list[ControlPoint]) -> list[dict]:
    return [
        {"pixel_x": p.pixel_x, "pixel_y": p.pixel_y, "court_x_m": p.court.x_m, "court_y_m": p.court.y_m}
        for p in points
    ]


_FRAME_720P = np.zeros((720, 1280, 3), dtype=np.uint8)


class TestTheEndpointReportsTheValidation:
    def test_a_mis_click_comes_back_as_not_validated_with_its_index_regression(self, api) -> None:
        """Symptom: the response had only a reprojection error, and the web had its own thresholds."""
        game_id = api.make_game("UPLOADED")
        points = _payload(_mis_clicked(_clicks(_SIX), index=2))
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME_720P):
            resp = api.request("POST", f"/games/{game_id}/calibration/control-points", json={"points": points})
        body = resp.json()
        assert resp.status_code == 200
        assert body["validated"] is False and body["outlier_indices"] == [2]
        assert api.game(game_id).control_point_set.validated is False

    def test_a_clean_calibration_comes_back_validated_regression(self, api) -> None:
        game_id = api.make_game("UPLOADED")
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME_720P):
            resp = api.request(
                "POST", f"/games/{game_id}/calibration/control-points",
                json={"points": _payload(_clicks(_SIX))},
            )
        body = resp.json()
        assert body["validated"] is True and body["outlier_indices"] == []
        assert body["reprojection_error"] is not None and body["reprojection_error"] < 0.05

    def test_the_resolution_of_the_calibration_is_stored_regression(self, api) -> None:
        """Symptom: a 1080p calibration applied to a 720p video read 720p pixels as 1080p ones."""
        game_id = api.make_game("UPLOADED")
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME_720P):
            api.request(
                "POST", f"/games/{game_id}/calibration/control-points",
                json={"points": _payload(_clicks(_SIX))},
            )
        cps = api.game(game_id).control_point_set
        assert (cps.frame_width, cps.frame_height) == (1280, 720)

    def test_a_profile_from_another_resolution_is_refused_regression(self, api, api_client) -> None:
        """Symptom: apply-profile copied the homography of 1920x1080 onto a 1280x720 video."""
        from playreveal.db.models import CalibrationProfile

        game_id = api.make_game("UPLOADED")
        with api_client.session_factory() as session:
            profile = CalibrationProfile(
                name="1080p", points_json=json.dumps(_payload(_clicks(_SIX))),
                homography_matrix_json=json.dumps(np.eye(3).tolist()), reprojection_error=0.01,
                frame_width=1920, frame_height=1080,
            )
            session.add(profile)
            session.commit()
            profile_id = profile.id

        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME_720P):
            resp = api.request("POST", f"/games/{game_id}/calibration/apply-profile/{profile_id}")
        assert resp.status_code == 422
        assert "1920" in resp.json()["detail"]
        assert api.game(game_id).status == "UPLOADED"


class TestAProfileKeepsTheResolutionOfItsCalibration:
    def test_a_saved_profile_records_the_frame_size_regression(self, api, api_client) -> None:
        """Symptom: a profile saved from a 720p calibration had no resolution, so it could be applied
        to any video and the pixels were silently misread."""
        from playreveal.db.models import CalibrationProfile

        game_id = api.make_game("UPLOADED")
        with patch("playreveal.api.routers.calibration._extract_frame", return_value=_FRAME_720P):
            api.request(
                "POST", f"/games/{game_id}/calibration/control-points",
                json={"points": _payload(_clicks(_SIX))},
            )
        resp = api.request("POST", "/calibration-profiles", json={"name": "720p", "game_id": game_id})
        assert resp.status_code == 201
        with api_client.session_factory() as session:
            profile = session.get(CalibrationProfile, resp.json()["id"])
            assert (profile.frame_width, profile.frame_height) == (1280, 720)


class TestCandidateFramesFailReadably:
    def test_no_readable_frame_is_a_422_not_an_empty_list_regression(self, api) -> None:
        """Symptom: a video that could not be read answered 200 with [], and the picker showed a
        blank page with no message."""
        from fastapi import HTTPException

        game_id = api.make_game("UPLOADED")
        unreadable = HTTPException(status_code=422, detail="Cannot extract frame from video")
        with patch("playreveal.api.routers.calibration._extract_frame", side_effect=unreadable):
            resp = api.request("GET", f"/games/{game_id}/calibration/frames")
        assert resp.status_code == 422
        assert "Cannot extract" in resp.json()["detail"]


class TestAnUnverifiableSubsetKeepsTheFit:
    def test_a_left_out_subset_without_homography_is_not_verifiable_regression(self) -> None:
        """Symptom (review of #152): if a leave-one-out subset has no homography (collinear points),
        the ValueError left fit() and the endpoint answered 422 although the full fit existed."""
        import cv2

        real = cv2.findHomography
        points = _clicks(_SIX)

        def only_the_full_set_fits(src, *args, **kwargs):
            return real(src, *args, **kwargs) if len(src) == len(points) else (None, None)

        with patch("cv2.findHomography", side_effect=only_the_full_set_fits):
            fit = CourtHomographyEstimator(points, CalibrationConfig()).fit()
        assert fit.max_error_m is None and fit.validated is False
        assert fit.matrix.matrix.shape == (3, 3)


class TestCalibrationThresholdsFromTheEnvironment:
    def test_the_thresholds_can_be_overridden_with_env_vars_regression(self, monkeypatch) -> None:
        """Symptom (review of #152): CalibrationConfig ignored PLAYREVEAL_* unlike every other
        threshold, so a deployment could not tune it."""
        from playreveal import config as config_module

        monkeypatch.setattr(config_module, "_default_config", None)
        monkeypatch.setenv("PLAYREVEAL_CALIBRATION_RANSAC_M", "0.2")
        monkeypatch.setenv("PLAYREVEAL_CALIBRATION_MAX_ERROR_M", "0.8")
        cfg = config_module.get_config()
        assert cfg.calibration.ransac_threshold_m == 0.2
        assert cfg.calibration.max_leave_one_out_error_m == 0.8
