"""Background task of the colour extraction: runs it and publishes the clusters (POST /teams/extract)."""

from __future__ import annotations

import json
import logging

from playreveal.config import Phase1Config
from playreveal.db.models import GameSession, GameStatus, TeamCluster
from playreveal.db.session import SessionLocal
from playreveal.detection.detector import ModelLoadError
from playreveal.pipeline.color_extraction import (
    ExtractionCancelledError,
    extract_colors_with_detection,
)

logger = logging.getLogger(__name__)


def run_extraction_background(game_id: str, video_path: str, cfg: Phase1Config) -> None:  # noqa: C901
    """Background worker: runs detection-based extraction and writes results to DB."""
    session = SessionLocal()
    try:
        game = session.get(GameSession, game_id)
        if game is None:
            return

        game.extraction_status = "RUNNING"
        game.extraction_progress_pct = 0.0
        game.extraction_cancel_requested = False  # reset any leftover flag
        session.commit()

        def _progress(pct: float) -> None:
            with SessionLocal() as _s:
                _g = _s.get(GameSession, game_id)
                if _g is not None:
                    _g.extraction_progress_pct = pct
                    _s.commit()

        def _cancel_check() -> bool:
            with SessionLocal() as _s:
                _g = _s.get(GameSession, game_id)
                return _g is not None and bool(_g.extraction_cancel_requested)

        try:
            centers = extract_colors_with_detection(video_path, cfg, _progress, _cancel_check)
        except ExtractionCancelledError:
            logger.info("Color extraction cancelled by user for game %s", game_id)
            _g2 = session.get(GameSession, game_id)
            if _g2 is not None:
                _g2.extraction_status = "CANCELLED"
                session.commit()
            return
        except ModelLoadError:
            raise  # the outer handler marks the task as ERROR
        except Exception:
            logger.exception("Detection-based extraction failed for game %s", game_id)
            centers = [[0.0, 0.0, 0.0]] * cfg.n_team_clusters

        # Re-fetch inside same session to write clusters
        game = session.get(GameSession, game_id)
        if game is None:
            return

        for c in list(game.clusters):
            session.delete(c)
        session.flush()

        game.status = GameStatus.TEAM_ASSIGNMENT
        for idx, hsv in enumerate(centers):
            session.add(
                TeamCluster(
                    game_id=game.id,
                    cluster_index=idx,
                    dominant_color_hsv=json.dumps(hsv),
                    assigned_label=None,
                    thumbnail_paths="[]",
                )
            )
        game.extraction_status = "DONE"
        game.extraction_progress_pct = 100.0
        session.commit()
    except Exception:
        logger.exception("Extraction background task crashed for game %s", game_id)
        try:
            game = session.get(GameSession, game_id)
            if game is not None:
                game.extraction_status = "ERROR"
                session.commit()
        except Exception:
            pass
    finally:
        session.close()
