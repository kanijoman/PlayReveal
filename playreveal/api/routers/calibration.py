"""Router: court calibration (GET /games/{id}/calibration/frame,
POST /games/{id}/calibration/control-points, DELETE /games/{id}/calibration).
"""

from __future__ import annotations

import base64
import json

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from playreveal.api.dependencies import config, db_session
from playreveal.api.schemas import (
    CandidateFrameResponse,
    HomographyPreviewResponse,
    SubmitControlPointsRequest,
)
from playreveal.api.transitions import NO_ANALYSIS, Action, check, claim, ready_if_analysed
from playreveal.config import Phase1Config
from playreveal.court.homography import CourtHomographyEstimator, InsufficientControlPointsError
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M, ControlPoint, CourtPoint
from playreveal.db.models import ControlPointSet, GameSession

router = APIRouter(prefix="/games/{game_id}/calibration", tags=["calibration"])

_JPEG_QUALITY = 85
_MIN_PLAYERS_FOR_FRAME = 5
_FRAME_AT_SECONDS = 30
_CANDIDATE_COUNT = 6
_THUMBNAIL_WIDTH = 320
_MIN_CANDIDATE_GAP_S = 30  # minimum seconds between consecutive candidate frames


def _get_game_or_404(game_id: str, session: Session) -> GameSession:
    game = session.get(GameSession, game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")
    return game


def _extract_frame(video_path: str, target_second: int = _FRAME_AT_SECONDS) -> np.ndarray:
    import cv2  # lazy — heavy import, avoid at module-load time
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * target_second))
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Cannot extract frame from video",
        )
    return frame  # cv2.VideoCapture.read returns tuple; ndarray confirmed by ok check above


def _frame_size(frame: np.ndarray) -> tuple[int, int]:
    """(width, height) in pixels, the resolution the homography is expressed in."""
    height, width = frame.shape[:2]
    return width, height


def _candidate_seconds(video_path: str, count: int = _CANDIDATE_COUNT) -> list[int]:
    """Return `count` unique candidate timestamps spread across the video."""
    import cv2  # lazy — heavy import, avoid at module-load time
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if total_frames > 0:
        duration = total_frames / fps
    else:
        # CAP_PROP_FRAME_COUNT is unreliable for many containers — seek to end instead.
        cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
        duration = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    cap.release()

    if duration <= 0:
        return [_FRAME_AT_SECONDS]

    # Distribute across [5 %, 95 %] of video duration.
    start = duration * 0.05
    end = duration * 0.95
    usable = end - start

    # Clamp count so no two consecutive frames are closer than _MIN_CANDIDATE_GAP_S,
    # but only apply the gap constraint when the video is long enough that it would
    # have a meaningful effect. For short videos (<= 2 × gap) we distribute evenly
    # up to the requested count regardless of gap.
    if usable > _MIN_CANDIDATE_GAP_S * 2:
        max_count_for_gap = max(1, int(usable / _MIN_CANDIDATE_GAP_S) + 1)
        actual_count = min(count, max_count_for_gap)
    else:
        actual_count = count

    step = (end - start) / (actual_count - 1) if actual_count > 1 else 0

    seen: set[int] = set()
    result: list[int] = []
    for i in range(actual_count):
        sec = max(0, round(start + step * i))
        # Guarantee uniqueness even when step < 1 s.
        while sec in seen:
            sec += 1
        seen.add(sec)
        result.append(sec)
    return result


@router.get("/frames", response_model=list[CandidateFrameResponse])
def list_candidate_frames(
    game_id: str, session: Session = Depends(db_session)
) -> list[CandidateFrameResponse]:
    """Return thumbnail frames distributed across the video for the user to pick from."""
    game = _get_game_or_404(game_id, session)
    seconds = _candidate_seconds(game.video_path)
    result: list[CandidateFrameResponse] = []
    for sec in seconds:
        try:
            frame = _extract_frame(game.video_path, sec)
        except HTTPException:
            continue
        # Scale to thumbnail width preserving aspect ratio
        h, w = frame.shape[:2]
        thumb_h = int(h * _THUMBNAIL_WIDTH / w) if w > 0 else _THUMBNAIL_WIDTH
        import cv2  # lazy — heavy import, avoid at module-load time
        thumb = cv2.resize(frame, (_THUMBNAIL_WIDTH, thumb_h), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
        result.append(
            CandidateFrameResponse(
                second=sec,
                thumbnail_base64=base64.b64encode(buf.tobytes()).decode(),
            )
        )
    if not result:
        # An empty list would look like a video with no frames: say the video cannot be read (#117).
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Cannot extract frames from video",
        )
    return result


@router.get("/frame", response_class=Response)
def get_calibration_frame(
    game_id: str,
    second: int = Query(default=_FRAME_AT_SECONDS, ge=0),
    session: Session = Depends(db_session),
) -> Response:
    """Returns a full-resolution JPEG frame at the requested timestamp."""
    game = _get_game_or_404(game_id, session)
    frame = _extract_frame(game.video_path, second)
    import cv2  # lazy — heavy import, avoid at module-load time
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.post("/control-points", response_model=HomographyPreviewResponse)
def submit_control_points(
    game_id: str,
    body: SubmitControlPointsRequest,
    discard_analysis: bool = False,
    session: Session = Depends(db_session),
    cfg: Phase1Config = Depends(config),  # noqa: B008
) -> HomographyPreviewResponse:
    """Compute homography from user-provided control points and persist result (DONE: only with *discard_analysis*)."""
    game = _get_game_or_404(game_id, session)
    check(game, Action.SET_CALIBRATION, discard_analysis=discard_analysis)
    control_points = [
        ControlPoint(
            pixel_x=p.pixel_x,
            pixel_y=p.pixel_y,
            court=CourtPoint(x_m=p.court_x_m, y_m=p.court_y_m),
        )
        for p in body.points
    ]
    # The frame first: it can fail (unreadable video) and then nothing must have been saved.
    frame = _extract_frame(game.video_path)
    try:
        fit = CourtHomographyEstimator(control_points, cfg.calibration).fit()
    except InsufficientControlPointsError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Homography computation failed: {exc}",
        ) from exc

    outliers = [i for i, inlier in enumerate(fit.inliers) if not inlier]
    response = _preview_response(
        frame, fit.matrix.matrix, fit.max_error_m, validated=fit.validated, outlier_indices=outliers,
    )
    _save_calibration(
        session, game,
        points_json=json.dumps([p.model_dump() for p in body.points]),
        matrix_json=json.dumps(fit.matrix.matrix.tolist()),
        reprojection_error=fit.max_error_m,
        validated=fit.validated,
        frame_size=_frame_size(frame),
        discard_analysis=discard_analysis,
    )
    return response


def _save_calibration(
    session: Session,
    game: GameSession,
    *,
    points_json: str,
    matrix_json: str,
    reprojection_error: float | None,
    validated: bool,
    frame_size: tuple[int, int],
    discard_analysis: bool,
) -> None:
    """Persist the calibration, atomically (409 if the game cannot change it now). An analysis made without it goes."""
    claim(session, game.id, Action.SET_CALIBRATION, ready_if_analysed(), discard_analysis=discard_analysis, **NO_ANALYSIS)
    cps = game.control_point_set
    if cps is None:
        cps = ControlPointSet(game_id=game.id)
        session.add(cps)
    cps.points_json = points_json
    cps.homography_matrix_json = matrix_json
    cps.reprojection_error = reprojection_error
    cps.validated = validated
    cps.frame_width, cps.frame_height = frame_size
    session.commit()


def _preview_response(
    frame: np.ndarray,
    homography: np.ndarray,
    reprojection_error: float | None,
    *,
    validated: bool,
    outlier_indices: list[int],
) -> HomographyPreviewResponse:
    """The bird's-eye preview of the reference frame under *homography*."""
    import cv2  # lazy — heavy import, avoid at module-load time

    preview_bgr = _build_bird_eye_preview(frame, homography)
    _, buf = cv2.imencode(".jpg", preview_bgr, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    return HomographyPreviewResponse(
        bird_eye_view_base64=base64.b64encode(buf.tobytes()).decode(),
        reprojection_error=reprojection_error,
        validated=validated,
        outlier_indices=outlier_indices,
    )


def _build_bird_eye_preview(
    frame: np.ndarray, homography: np.ndarray, width: int = 600, height: int = 400
) -> np.ndarray:
    """Project the reference frame to a bird's-eye view for the UI preview.

    homography maps pixel coords → court metres.  We compose with a scale matrix so
    the output fills the requested canvas (width × height pixels).
    """
    scale = np.array(
        [
            [width / COURT_LENGTH_M, 0.0, 0.0],
            [0.0, height / COURT_WIDTH_M, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    composed = scale @ homography
    import cv2  # lazy — heavy import, avoid at module-load time
    return cv2.warpPerspective(frame, composed, (width, height))


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def delete_calibration(game_id: str, session: Session = Depends(db_session)) -> None:
    """Remove the control-point set so the user can recalibrate."""
    game = _get_game_or_404(game_id, session)
    claim(session, game_id, Action.CLEAR_CALIBRATION)
    if game.control_point_set is not None:
        session.delete(game.control_point_set)
    session.commit()


@router.post("/apply-profile/{profile_id}", response_model=HomographyPreviewResponse)
def apply_calibration_profile(
    game_id: str,
    profile_id: int,
    discard_analysis: bool = False,
    session: Session = Depends(db_session),
) -> HomographyPreviewResponse:
    """Apply a saved calibration profile to this game without re-picking points (DONE: only with *discard_analysis*)."""
    from playreveal.db.models import CalibrationProfile  # avoid circular import at module level

    game = _get_game_or_404(game_id, session)
    check(game, Action.SET_CALIBRATION, discard_analysis=discard_analysis)
    profile = session.get(CalibrationProfile, profile_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profile not found")

    frame = _extract_frame(game.video_path)
    size = _frame_size(frame)
    if profile.frame_width is not None and profile.frame_height is not None:
        if (profile.frame_width, profile.frame_height) != size:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"El perfil es de {profile.frame_width}×{profile.frame_height} px y el vídeo "
                    f"es de {size[0]}×{size[1]} px: la homografía no aplica a esta resolución."
                ),
            )

    homography = np.array(json.loads(profile.homography_matrix_json), dtype=np.float64)
    response = _preview_response(
        frame, homography, profile.reprojection_error, validated=True, outlier_indices=[],
    )
    _save_calibration(
        session, game,
        points_json=profile.points_json,
        matrix_json=profile.homography_matrix_json,
        reprojection_error=profile.reprojection_error,
        validated=True,
        frame_size=size,
        discard_analysis=discard_analysis,
    )
    return response
