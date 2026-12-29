"""The state machine of a game: which action is allowed from which status (#99).

Every endpoint that changes the state of a game goes through ``claim``: the check and the change are one ``UPDATE ... WHERE status IN (...)``, so two requests cannot both
pass the same check (two tabs pressing "Analyse"). A request that does
not fit is a 409 with a readable reason. Routers orchestrate, this module decides.
"""

from __future__ import annotations

import enum
import json
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import ColumnElement, case, literal, update
from sqlalchemy.orm import Session

from playreveal.db.models import GameSession, GameStatus

RESTART_REASON = "Interrupted by a server restart"


class Action(enum.StrEnum):
    """What a request wants to do; the value completes "Cannot ... while the game is X"."""

    START_ANALYSIS = "start the analysis"
    SET_CALIBRATION = "change the calibration"
    CLEAR_CALIBRATION = "remove the calibration"
    DELETE = "delete the game"


_S = GameStatus

# Source statuses of each action. A finished analysis (DONE) fixes the calibration it was computed
# with: changing it discards the analysis (NO_ANALYSIS). The court is found in the video
# when it is analysed, so marking it by hand is asked for nowhere and possible before and after (#20).
ALLOWED_FROM: dict[Action, frozenset[GameStatus]] = {
    Action.START_ANALYSIS: frozenset({_S.UPLOADED, _S.DONE, _S.FAILED}),
    Action.SET_CALIBRATION: frozenset({_S.UPLOADED, _S.DONE, _S.FAILED}),
    Action.CLEAR_CALIBRATION: frozenset({_S.UPLOADED, _S.FAILED}),
    Action.DELETE: frozenset(set(GameStatus) - {_S.ANALYZING}),
}

# These throw the finished analysis away. Whoever asks may not have seen it finish (a page left open while it ran), so
# from DONE they are only for a request that says that it knows: `discard_analysis`.
_LOSE_ANALYSIS = frozenset({Action.START_ANALYSIS, Action.SET_CALIBRATION})

# What a game keeps of its analysis, when it has none.
NO_ANALYSIS: dict[str, Any] = {
    "timeline_path": None,
    "quality_report_path": None,
    "analysis_progress_pct": 0.0,
    "analysis_current_step": "",
    "analysis_started_at": None,
    "analysis_remaining_s": None,
    "analysis_errors": "[]",
}


def uploaded_if_analysed() -> ColumnElement[Any]:
    """The status of a game that loses its analysis, for `claim`: the one it had before it."""
    uploaded = literal(_S.UPLOADED, GameSession.status.type)
    return case((GameSession.status.in_([_S.DONE, _S.FAILED]), uploaded), else_=GameSession.status)


def _sources(action: Action, discard_analysis: bool) -> frozenset[GameStatus]:
    """The statuses from which a request for *action* is attended."""
    allowed = ALLOWED_FROM[action]
    return allowed - {_S.DONE} if action in _LOSE_ANALYSIS and not discard_analysis else allowed


def _conflict(session: Session, game_id: str, action: Action, discard_analysis: bool) -> HTTPException:
    """The HTTP error that explains why *action* does not apply to the game now."""
    session.rollback()
    game = session.get(GameSession, game_id)
    if game is None:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return _refusal(action, _reason(game, action, discard_analysis))


def _refusal(action: Action, reason: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Cannot {action} while {reason}")


def _reason(game: GameSession, action: Action, discard_analysis: bool) -> str:
    """Why *action* was refused for the game as it is now."""
    if game.status not in ALLOWED_FROM[action]:
        return f"the game is {game.status}"
    if game.status not in _sources(action, discard_analysis):
        return "the game has a finished analysis, unless it is to be discarded (discard_analysis=true)"
    return f"the game changed state (now {game.status}); try again"


def claim(
    session: Session,
    game_id: str,
    action: Action,
    target: GameStatus | ColumnElement[Any] | None = None,
    *,
    discard_analysis: bool = False,
    **values: Any,
) -> None:
    """Atomically move the game to *target* (and set *values*) if *action* applies to its status.

    An action that loses a finished analysis is refused without *discard_analysis* (#20).

    Raises 404 if the game does not exist and 409 if the action does not fit. Does not commit:
    the caller commits together with the rest of its writes (or rolls back).
    """
    conditions: list[Any] = [GameSession.id == game_id, GameSession.status.in_(_sources(action, discard_analysis))]
    changes: dict[str, Any] = dict(values)
    if target is not None:
        changes["status"] = target
    if not changes:
        changes["status"] = GameSession.status  # a guarded no-op: the WHERE is the check
    done = session.execute(update(GameSession).where(*conditions).values(**changes))
    if done.rowcount != 1:  # type: ignore[attr-defined]
        raise _conflict(session, game_id, action, discard_analysis)


def hold(session: Session, game: GameSession) -> None:
    """Read the game again, with what hangs from it, and let nobody else write until this transaction ends.

    For what is decided from what the game has now. A no-op ``UPDATE`` takes SQLite's write lock, as in ``claim``.
    """
    held = session.execute(update(GameSession).where(GameSession.id == game.id).values(status=GameSession.status))
    if held.rowcount != 1:  # type: ignore[attr-defined]
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    session.refresh(game)


def check(game: GameSession, action: Action, *, discard_analysis: bool = False) -> None:
    """Early, non-atomic 409 for an *action* that cannot apply: cheap, before the slow work.

    ``claim`` is still what decides, atomically, when the work is done.
    """
    if game.status not in _sources(action, discard_analysis):
        raise _refusal(action, _reason(game, action, discard_analysis))


def reconcile_interrupted(session: Session) -> int:
    """Mark as failed the work that died with the previous process; returns how many games changed.

    BackgroundTasks do not survive a restart: a game left in ANALYZING would stay that way
    forever (and refuse every action meanwhile).
    """
    changed = 0
    for game in session.query(GameSession).filter(GameSession.status == GameStatus.ANALYZING):
        game.status = GameStatus.FAILED
        game.analysis_errors = json.dumps([RESTART_REASON])
        changed += 1
    session.commit()
    return changed
