"""The quality report says whether the homography of the analysis was verified (#153).

A calibration the backend itself marked as not reliable (4 points that cannot be checked, or a
click discarded by RANSAC) still lets the game go on; the report carries the warning instead of
presenting positions, distances and speeds as if the court mapping were sound.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from playreveal.api.routers.analysis import _store_result
from playreveal.config import Phase1Config
from playreveal.db.models import ControlPointSet
from playreveal.metrics.quality import QualityReport
from playreveal.pipeline.phase1 import Phase1Result

pytestmark = pytest.mark.unit


def _report() -> QualityReport:
    return QualityReport(
        video_path="v.mp4", total_frames=10, avg_detections_per_frame=8.0, frames_below_min_players=0,
        track_id_switch_count=0, ball_visibility_ratio=1.0, avg_track_confidence=0.9, lost_track_ratio=0.0,
    )


def _store(api, tmp_path: Path, *, calibration: bool | None) -> dict[str, object]:
    """Run the result storing of a finished analysis; calibration: None = none, else its `validated`."""
    game_id = api.make_game("ANALYZING")
    cfg = Phase1Config(output_dir=tmp_path)
    timeline = tmp_path / "timeline.json"
    timeline.write_text("{}", encoding="utf-8")
    with api._factory() as session:
        if calibration is not None:
            session.add(ControlPointSet(
                game_id=game_id, points_json="[]", homography_matrix_json=json.dumps([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                validated=calibration))
            session.commit()
        from playreveal.db.models import GameSession

        game = session.get(GameSession, game_id)
        cfg.game_dir(game_id).mkdir(parents=True, exist_ok=True)
        _store_result(session, game, Phase1Result(success=True, quality_report=_report(), timeline_path=timeline), cfg)
        path = Path(game.quality_report_path)
    return json.loads(path.read_text(encoding="utf-8"))


class TestReportCarriesTheCalibrationVerdict:
    @pytest.mark.parametrize(("calibration", "expected"), [(True, True), (False, False), (None, None)])
    def test_validated_flag_of_the_homography_used(self, api, tmp_path, calibration, expected) -> None:
        assert _store(api, tmp_path, calibration=calibration)["calibration_validated"] is expected

    def test_a_report_of_the_pipeline_alone_does_not_claim_a_verdict(self) -> None:
        assert _report().calibration_validated is None
