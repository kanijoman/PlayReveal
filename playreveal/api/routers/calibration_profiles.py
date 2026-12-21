"""Router: calibration profile CRUD (GET/POST/DELETE /calibration-profiles)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from playreveal.api.dependencies import db_session
from playreveal.api.schemas import CalibrationProfileResponse, SaveCalibrationProfileRequest
from playreveal.db.models import CalibrationProfile, ControlPointSet, GameSession

router = APIRouter(prefix="/calibration-profiles", tags=["calibration-profiles"])


def _get_profile_or_404(profile_id: int, session: Session) -> CalibrationProfile:
    profile = session.get(CalibrationProfile, profile_id)
    if profile is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profile not found")
    return profile


@router.get("", response_model=list[CalibrationProfileResponse])
def list_profiles(session: Session = Depends(db_session)) -> list[CalibrationProfile]:
    """List all saved calibration profiles, newest first."""
    return (
        session.query(CalibrationProfile)
        .order_by(CalibrationProfile.created_at.desc())
        .all()
    )


@router.post("", response_model=CalibrationProfileResponse, status_code=status.HTTP_201_CREATED)
def save_profile(
    body: SaveCalibrationProfileRequest,
    session: Session = Depends(db_session),
) -> CalibrationProfile:
    """Save the validated calibration of a game as a named reusable profile."""
    game = session.get(GameSession, body.game_id)
    if game is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Game not found")

    cps: ControlPointSet | None = game.control_point_set
    if cps is None or not cps.validated or cps.homography_matrix_json is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Game has no validated calibration to save.",
        )

    profile = CalibrationProfile(
        name=body.name,
        points_json=cps.points_json,
        homography_matrix_json=cps.homography_matrix_json,
        reprojection_error=cps.reprojection_error or 0.0,
        frame_width=cps.frame_width,
        frame_height=cps.frame_height,
    )
    session.add(profile)
    session.commit()
    session.refresh(profile)
    return profile


@router.delete("/{profile_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_profile(profile_id: int, session: Session = Depends(db_session)) -> None:
    """Delete a saved calibration profile."""
    profile = _get_profile_or_404(profile_id, session)
    session.delete(profile)
    session.commit()
