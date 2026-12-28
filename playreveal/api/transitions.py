"""The state machine of a game: which action is allowed from which status (#99).

Every endpoint that changes the state of a game goes through ``claim`` (or ``start_extraction``):
the check and the change are one ``UPDATE ... WHERE status IN (...)``, so two requests cannot both
pass the same check (two tabs pressing "Analyse", a double click on "Extract"). A request that does
not fit is a 409 with a readable reason. Routers orchestrate, this module decides.
"""

from __future__ import annotations

import enum
import json
import uuid
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import ColumnElement, case, literal, update
from sqlalchemy.orm import Session

from playreveal.db.models import GameSession, GameStatus

RESTART_REASON = "Interrupted by a server restart"

EXTRACTION_RUNNING = "RUNNING"


class Action(enum.StrEnum):
    """What a request wants to do; the value completes "Cannot ... while the game is X"."""

    START_ANALYSIS = "start the analysis"
    EXTRACT_COLORS = "extract the team colours"
    ASSIGN_TEAMS = "assign the teams"
    SET_CALIBRATION = "change the calibration"
    CLEAR_CALIBRATION = "remove the calibration"
    DELETE = "delete the game"


_S = GameStatus

# Source statuses of each action. A finished analysis (DONE) fixes the calibration and the teams it
# was computed with: redoing either of them discards it (NO_ANALYSIS). The court is found in the video
# when it is analysed, so marking it by hand is asked for nowhere and possible before and after (#20).
ALLOWED_FROM: dict[Action, frozenset[GameStatus]] = {
    Action.START_ANALYSIS: frozenset({_S.READY, _S.FAILED}),
    Action.EXTRACT_COLORS: frozenset({_S.UPLOADED, _S.TEAM_ASSIGNMENT, _S.READY, _S.DONE, _S.FAILED}),
    Action.ASSIGN_TEAMS: frozenset({_S.TEAM_ASSIGNMENT, _S.READY}),
    Action.SET_CALIBRATION: frozenset({_S.UPLOADED, _S.TEAM_ASSIGNMENT, _S.READY, _S.DONE, _S.FAILED}),
    Action.CLEAR_CALIBRATION: frozenset({_S.UPLOADED, _S.TEAM_ASSIGNMENT, _S.READY, _S.FAILED}),
    Action.DELETE: frozenset(set(GameStatus) - {_S.ANALYZING}),
}

# These throw the finished analysis away. Whoever asks may not have seen it finish (a page left open while it ran), so
# from DONE they are only for a request that says that it knows: `discard_analysis`.
_LOSE_ANALYSIS = frozenset({Action.EXTRACT_COLORS, Action.SET_CALIBRATION})

# A running colour extraction will replace the clusters: these would act on rows about to vanish.
_NOT_WHILE_EXTRACTING = frozenset(
    {Action.START_ANALYSIS, Action.ASSIGN_TEAMS, Action.CLEAR_CALIBRATION, Action.DELETE}
)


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

# "Do not compare the extraction run": claim's default, distinct from None (a game without a run).
_ANY_RUN: Any = object()


def ready_if_analysed() -> ColumnElement[Any]:
    """The status of a game that loses its analysis but keeps its teams, for `claim`: the one it had before it."""
    ready = literal(_S.READY, GameSession.status.type)
    return case((GameSession.status.in_([_S.DONE, _S.FAILED]), ready), else_=GameSession.status)


def _sources(action: Action, discard_analysis: bool) -> frozenset[GameStatus]:
    """The statuses from which a request for *action* is attended."""
    allowed = ALLOWED_FROM[action]
    return allowed - {_S.DONE} if action in _LOSE_ANALYSIS and not discard_analysis else allowed


def _conflict(
    session: Session, game_id: str, action: Action, expected_run: Any = _ANY_RUN, discard_analysis: bool = False
) -> HTTPException:
    """The HTTP error that explains why *action* does not apply to the game now."""
    session.rollback()
    game = session.get(GameSession, game_id)
    if game is None:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return _refusal(action, _reason(game, action, expected_run, discard_analysis))


def _refusal(action: Action, reason: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Cannot {action} while {reason}")


def _reason(
    game: GameSession, action: Action, expected_run: Any = _ANY_RUN, discard_analysis: bool = False
) -> str:
    """Why *action* was refused for the game as it is now."""
    if game.status not in ALLOWED_FROM[action]:
        return f"the game is {game.status}"
    if game.status not in _sources(action, discard_analysis):
        return "the game has a finished analysis, unless it is to be discarded (discard_analysis=true)"
    if action in _NOT_WHILE_EXTRACTING and game.extraction_status == EXTRACTION_RUNNING:
        return f"the colour extraction is running (game status: {game.status})"
    if expected_run is not _ANY_RUN and game.extraction_run_id != expected_run:
        return "the team colours were extracted again (reload the clusters and label them again)"
    return f"the game changed state (now {game.status}); try again"


def claim(
    session: Session,
    game_id: str,
    action: Action,
    target: GameStatus | ColumnElement[Any] | None = None,
    *,
    extraction_run_id: Any = _ANY_RUN,
    discard_analysis: bool = False,
    **values: Any,
) -> None:
    """Atomically move the game to *target* (and set *values*) if *action* applies to its status.

    With *extraction_run_id* the claim only holds while that is the extraction run of the game
    (``None`` meaning a game without one): the caller acts on the clusters of that run (#151).
    An action that loses a finished analysis is refused without *discard_analysis* (#20).

    Raises 404 if the game does not exist and 409 if the action does not fit. Does not commit:
    the caller commits together with the rest of its writes (or rolls back).
    """
    conditions: list[Any] = [GameSession.id == game_id, GameSession.status.in_(_sources(action, discard_analysis))]
    if action in _NOT_WHILE_EXTRACTING:
        conditions.append(GameSession.extraction_status != EXTRACTION_RUNNING)
    if extraction_run_id is not _ANY_RUN:
        conditions.append(
            GameSession.extraction_run_id.is_(None)
            if extraction_run_id is None
            else GameSession.extraction_run_id == extraction_run_id
        )
    changes: dict[str, Any] = dict(values)
    if target is not None:
        changes["status"] = target
    if not changes:
        changes["status"] = GameSession.status  # a guarded no-op: the WHERE is the check
    done = session.execute(update(GameSession).where(*conditions).values(**changes))
    if done.rowcount != 1:  # type: ignore[attr-defined]
        raise _conflict(session, game_id, action, extraction_run_id, discard_analysis)


def check(game: GameSession, action: Action, *, discard_analysis: bool = False) -> None:
    """Early, non-atomic 409 for an *action* that cannot apply: cheap, before the slow work.

    ``claim`` is still what decides, atomically, when the work is done.
    """
    if game.status not in _sources(action, discard_analysis):
        raise _refusal(action, _reason(game, action, discard_analysis=discard_analysis))


def start_extraction(session: Session, game_id: str, *, discard_analysis: bool = False) -> str:
    """Atomically take over the extraction fields for a new run and return its id.

    Allowed unless a run is going and has not been asked to stop: a run that was cancelled but has
    not noticed yet is replaced (it sees its id is no longer current, stops and publishes nothing).
    """
    run_id = str(uuid.uuid4())
    done = session.execute(
        update(GameSession)
        .where(
            GameSession.id == game_id,
            GameSession.status.in_(_sources(Action.EXTRACT_COLORS, discard_analysis)),
            (GameSession.extraction_status != EXTRACTION_RUNNING) | GameSession.extraction_cancel_requested,
        )
        .values(
            extraction_status=EXTRACTION_RUNNING,
            extraction_progress_pct=0.0,
            extraction_cancel_requested=False,
            extraction_error=None,
            extraction_run_id=run_id,
        )
    )
    if done.rowcount != 1:  # type: ignore[attr-defined]
        raise _extraction_conflict(session, game_id, discard_analysis)
    session.commit()
    return run_id


def _extraction_conflict(session: Session, game_id: str, discard_analysis: bool) -> HTTPException:
    session.rollback()
    game = session.get(GameSession, game_id)
    if game is None:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    if game.status not in _sources(Action.EXTRACT_COLORS, discard_analysis):
        return _refusal(Action.EXTRACT_COLORS, _reason(game, Action.EXTRACT_COLORS, discard_analysis=discard_analysis))
    detail = "A colour extraction is already running; cancel it first to start another"
    return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)


def reconcile_interrupted(session: Session) -> int:
    """Mark as failed the work that died with the previous process; returns how many games changed.

    BackgroundTasks do not survive a restart: a game left in ANALYZING, or with a colour extraction
    RUNNING, would stay that way forever (and refuse every action meanwhile).
    """
    changed = 0
    for game in session.query(GameSession).filter(GameSession.status == GameStatus.ANALYZING):
        game.status = GameStatus.FAILED
        game.analysis_errors = json.dumps([RESTART_REASON])
        changed += 1
    for game in session.query(GameSession).filter(GameSession.extraction_status == EXTRACTION_RUNNING):
        game.extraction_status = "ERROR"
        game.extraction_error = RESTART_REASON
        game.extraction_run_id = None
        changed += 1
    session.commit()
    return changed
