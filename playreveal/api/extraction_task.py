"""Background task of the colour extraction: runs it and publishes the clusters (POST /teams/extract).

A run owns the extraction fields of the game while ``game.extraction_run_id`` is its id. Every write
of the task is guarded by that id: a run that was cancelled and replaced finds it is no longer the
current one, stops and publishes nothing (two runs never write at once).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import delete, update

from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus, TeamCluster
from playreveal.db.session import SessionLocal
from playreveal.detection.detector import ModelLoadError
from playreveal.pipeline.color_extraction import (
    ExtractionCancelledError,
    ExtractionError,
    extract_colors_with_detection,
)

logger = logging.getLogger(__name__)


def _update_if_current(game_id: str, run_id: str, **values: Any) -> bool:
    """Write *values* on the game only if *run_id* is still the current run. True if it was."""
    with SessionLocal() as session:
        done = session.execute(
            update(GameSession)
            .where(GameSession.id == game_id, GameSession.extraction_run_id == run_id)
            .values(**values)
        )
        session.commit()
        return bool(done.rowcount == 1)  # type: ignore[attr-defined]


def _is_cancelled(game_id: str, run_id: str) -> bool:
    """Asked to stop, replaced by a newer run, or the game is gone."""
    with SessionLocal() as session:
        game = session.get(GameSession, game_id)
        return game is None or game.extraction_run_id != run_id or bool(game.extraction_cancel_requested)


def _publish(game_id: str, run_id: str, centers: list[list[float]]) -> bool:
    """Replace the clusters and finish the run in one transaction; False if it published nothing.

    Nothing is published when the run is stale, the game is being analysed or a cancel was requested.

    Redoing the teams invalidates a finished analysis: the report was computed with the old ones.
    """
    with SessionLocal() as session:
        done = session.execute(
            update(GameSession)
            .where(
                GameSession.id == game_id,
                GameSession.extraction_run_id == run_id,
                GameSession.status != GameStatus.ANALYZING,
                GameSession.extraction_cancel_requested.is_(False),  # a late cancel wins, atomically
            )
            .values(
                status=GameStatus.TEAM_ASSIGNMENT,
                timeline_path=None,
                quality_report_path=None,
                analysis_progress_pct=0.0,
                analysis_current_step="",
                analysis_errors="[]",
                extraction_status="DONE",
                extraction_progress_pct=100.0,
            )
        )
        if done.rowcount != 1:  # type: ignore[attr-defined]
            session.rollback()
            return False
        session.execute(delete(TeamCluster).where(TeamCluster.game_id == game_id))
        session.add_all(
            TeamCluster(
                game_id=game_id,
                cluster_index=idx,
                dominant_color_hsv=json.dumps(hsv),
                assigned_label=None,
                thumbnail_paths="[]",
            )
            for idx, hsv in enumerate(centers)
        )
        session.commit()
        return True


def _fail(game_id: str, run_id: str, reason: str) -> None:
    """End the run as ERROR with its reason; the previous clusters and the analysis stay as they were."""
    _update_if_current(game_id, run_id, extraction_status="ERROR", extraction_error=reason)


def run_extraction_background(game_id: str, video_path: str, cfg: Phase1Config, run_id: str) -> None:
    """Background worker of run *run_id*: extract the colours and publish them."""

    def progress(pct: float) -> None:
        _update_if_current(game_id, run_id, extraction_progress_pct=pct)

    try:
        try:
            centers = extract_colors_with_detection(
                video_path, cfg, progress, lambda: _is_cancelled(game_id, run_id)
            )
        except ExtractionCancelledError:
            logger.info("Color extraction cancelled for game %s (run %s)", game_id, run_id)
            _update_if_current(game_id, run_id, extraction_status="CANCELLED")
            return
        if not _publish(game_id, run_id, centers):
            # still the current run but not published: a cancel arrived after the last check
            _update_if_current(game_id, run_id, extraction_status="CANCELLED")
    except (ExtractionError, ModelLoadError) as exc:
        logger.warning("Colour extraction failed for game %s: %s", game_id, exc)
        _fail(game_id, run_id, str(exc))
    except Exception as exc:
        logger.exception("Colour extraction crashed for game %s", game_id)
        _fail(game_id, run_id, f"Unexpected error ({type(exc).__name__}): {exc}")
