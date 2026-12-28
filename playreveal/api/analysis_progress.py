"""How far the analysis of a game has got, for whoever waits for it: that of a whole match takes most of an hour (#17)."""

from __future__ import annotations

import time
from collections.abc import Callable

from sqlalchemy import update

from playreveal.db import session as database
from playreveal.db.models import GameSession

_STORED_EVERY_S = 2.0  # the web asks for it that often
_PACE_AFTER_S = 10.0  # what a step takes to show how fast it goes


class AnalysisProgress:
    """The *progress_cb* of the pipeline that analyses a game: it leaves in the game the percentage, the step and the time
    that is left. A new step at once; the rest, every couple of seconds.

    The time comes from how fast the step has gone since it began, and not the analysis: one that goes on from another
    jumps in a second to where that one was.
    """

    def __init__(self, game_id: str, clock: Callable[[], float] = time.monotonic) -> None:
        self._game_id, self._clock = game_id, clock
        self._step, self._began, self._from = "", 0.0, 0.0  # the one going on, when it began and at what percentage
        self._stored = 0.0
        self._pace = 0.0  # points per second

    def __call__(self, pct: float, step: str) -> None:
        now = self._clock()
        if step != self._step:
            self._step, self._began, self._from = step, now, pct
        elif now - self._stored < _STORED_EVERY_S:
            return
        self._stored = now
        with database.SessionLocal() as session:
            session.execute(update(GameSession).where(GameSession.id == self._game_id).values(
                analysis_progress_pct=pct, analysis_current_step=step, analysis_remaining_s=self._left(now, pct)))
            session.commit()

    def _left(self, now: float, pct: float) -> float | None:
        """Seconds. A step that says nothing on its way goes at the pace of the one before."""
        if now - self._began >= _PACE_AFTER_S and pct > self._from:
            self._pace = (pct - self._from) / (now - self._began)
        return (100.0 - pct) / self._pace if self._pace else None
