"""How far an analysis has got and how long it has left: that of a whole match takes most of an hour (#17)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from playreveal.api.analysis_progress import AnalysisProgress
from playreveal.db import session as database
from playreveal.db.models import Base, GameSession, TeamScope

pytestmark = pytest.mark.unit

_Report = tuple[float, float, str]  # when it comes, percentage and step


def _stored(api, reports: list[_Report]) -> list[tuple[float, str, float | None]]:
    """What the game says of its analysis after each of those *reports* of the pipeline."""
    game_id, now, stored = api.make_game("ANALYZING"), [0.0], []
    progress = AnalysisProgress(game_id, clock=lambda: now[0])
    for now[0], pct, step in reports:
        progress(pct, step)
        game = api.game(game_id)
        stored.append((game.analysis_progress_pct, game.analysis_current_step, game.analysis_remaining_s))
    return stored


class TestWhatIsStored:
    def test_it_moves_every_couple_of_seconds_regression(self, api) -> None:
        """Symptom: only every five points were stored, and those of a match are two minutes in which nothing moved."""
        stored = _stored(api, [(0.0, 8.0, "detecting"), (1.9, 8.1, "detecting"), (2.0, 8.2, "detecting"), (3.9, 8.3, "detecting"),
                               (4.0, 8.4, "detecting")])
        assert [pct for pct, _, _ in stored] == [8.0, 8.0, 8.2, 8.2, 8.4]

    def test_a_step_is_stored_as_soon_as_it_begins(self, api) -> None:
        stored = _stored(api, [(0.0, 0.0, "loading_video"), (0.1, 2.0, "calibrating"), (0.2, 8.0, "detecting")])
        assert [(pct, step) for pct, step, _ in stored] == [(0.0, "loading_video"), (2.0, "calibrating"), (8.0, "detecting")]


class TestTheTimeLeft:
    def test_it_comes_from_how_fast_the_step_goes(self, api) -> None:
        """One point every five seconds: from 10 %, 90 of them. The first seconds of a step say little of its pace."""
        stored = _stored(api, [(0.0, 8.0, "detecting"), (5.0, 8.4, "detecting"), (10.0, 10.0, "detecting"), (460.0, 100.0, "detecting")])
        assert [left for _, _, left in stored] == [None, None, pytest.approx(450.0), 0.0]

    def test_what_another_analysis_had_done_does_not_count(self, api) -> None:
        """One that goes on from there is at 60 % in a second."""
        stored = _stored(api, [(0.0, 2.0, "calibrating"), (1.0, 60.0, "detecting"), (21.0, 61.0, "detecting")])
        assert [left for _, _, left in stored] == [None, None, pytest.approx(39 * 20.0)]

    def test_a_step_that_says_nothing_goes_at_the_pace_of_the_one_before(self, api) -> None:
        stored = _stored(api, [(0.0, 84.0, "tracking"), (20.0, 94.0, "tracking"), (21.0, 94.0, "signals"), (51.0, 96.0, "exporting")])
        assert [left for _, _, left in stored] == [None, *map(pytest.approx, (12.0, 12.0, 8.0))]


class TestTheStatusOfAGame:
    def _times(self, api, state: str, **fields: object) -> tuple[float | None, float | None]:
        status = api.request("GET", f"/games/{api.make_game(state, **fields)}/analysis/status").json()
        return status["elapsed_s"], status["remaining_s"]

    def test_says_how_long_it_has_been_going_and_how_long_it_has_left(self, api) -> None:
        began = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=2)
        elapsed, remaining = self._times(api, "ANALYZING", analysis_started_at=began, analysis_remaining_s=321.5)
        assert elapsed == pytest.approx(120.0, abs=10.0) and remaining == 321.5

    def test_does_not_say_it_when_it_is_not_known(self, api) -> None:
        """Of one that has just begun, and of one that began before it was written down."""
        assert self._times(api, "ANALYZING") == (None, None)

    @pytest.mark.parametrize("state", ["READY", "DONE", "FAILED"])
    def test_nor_when_nothing_is_going(self, api, state: str) -> None:
        assert self._times(api, state, analysis_started_at=datetime(2026, 12, 28), analysis_remaining_s=5.0) == (None, None)

    def test_an_analysis_that_starts_again_counts_from_there(self, api) -> None:
        game_id = api.make_game("FAILED", analysis_started_at=datetime(2026, 12, 1), analysis_remaining_s=5.0)
        with patch("playreveal.api.routers.analysis._run_pipeline_task"):
            api.request("POST", f"/games/{game_id}/analysis/start")
        status = api.request("GET", f"/games/{game_id}/analysis/status").json()
        assert 0.0 <= status["elapsed_s"] < 60.0 and status["remaining_s"] is None


def test_a_database_from_before_gets_the_columns_of_now(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        for column in ("analysis_started_at", "analysis_remaining_s"):
            conn.execute(text(f"ALTER TABLE game_sessions DROP COLUMN {column}"))
    monkeypatch.setattr(database, "engine", engine)
    database.init_db()
    with Session(engine) as session:
        session.add(GameSession(name="game", video_path="video.mp4", analyzed_team=TeamScope.BOTH))
        session.commit()
        assert session.query(GameSession).one().analysis_started_at is None
    engine.dispose()
