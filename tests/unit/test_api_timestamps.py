"""Timestamps leave the API with their time zone (#121).

SQLite stores ``created_at`` as ``CURRENT_TIMESTAMP`` (UTC, no zone). A naive ISO string is read by
browsers as local time, so the list showed games created one or two hours before they were.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


class TestCreatedAtCarriesItsZone:
    def test_a_game_created_at_is_serialized_as_utc_regression(self, api) -> None:
        """Symptom: GET /games returned "2026-12-17T07:00:55" (UTC without zone) and the web showed
        it as local time, one or two hours early."""
        game_id = api.make_game("UPLOADED")
        body = api.request("GET", f"/games/{game_id}").json()
        assert body["created_at"].endswith(("Z", "+00:00")), body["created_at"]

    def test_the_game_list_serializes_created_at_as_utc_regression(self, api) -> None:
        """Symptom: the same naive timestamp in the list used by the dashboard."""
        api.make_game("UPLOADED")
        rows = api.request("GET", "/games").json()
        assert rows and rows[0]["created_at"].endswith(("Z", "+00:00")), rows[0]["created_at"]

    def test_a_calibration_profile_created_at_is_serialized_as_utc_regression(self, api, api_client) -> None:
        """Symptom: profiles had the same naive timestamp as games."""
        from playreveal.db.models import CalibrationProfile

        with api_client.session_factory() as session:
            session.add(CalibrationProfile(
                name="perfil", points_json="[]", homography_matrix_json="[]", reprojection_error=0.1,
            ))
            session.commit()
        rows = api.request("GET", "/calibration-profiles").json()
        assert rows and rows[0]["created_at"].endswith(("Z", "+00:00")), rows[0]["created_at"]
