"""Router: court annotation of the calibration bench (#183), under /bench/court.

GET /clips (frames to annotate per clip), GET /clips/{id}/frames/{n}/image, GET and PUT
/clips/{id}/frames/{n}/points, POST /clips/{id}/overlay (the court the points define, drawn while
they are placed). The frames come from bench/court-frames.json, their pictures from
`scripts/bench.py court-frames`, and the points are saved in the clip's keypoints.json.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse

from playreveal.api.dependencies import config
from playreveal.api.schemas import (
    BenchCourtClipResponse,
    BenchCourtFrameResponse,
    CourtOverlayResponse,
    CourtPoints,
)
from playreveal.config import EvaluationConfig, Phase1Config, PreannotationConfig
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, BenchClip, load_manifest
from playreveal.evaluation.court_annotation import (
    court_frame_path,
    court_overlay,
    frame_points,
    load_court_frames,
    save_court_frame,
)
from playreveal.evaluation.errors import describe_error

router = APIRouter(prefix="/bench/court", tags=["bench"])


def _unprocessable(err: ValueError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=describe_error(err))


def _bench(cfg: Phase1Config) -> tuple[dict[str, BenchClip], dict[str, list[int]]]:
    """Clips of the manifest and the frames to annotate of each (422 if the list does not fit)."""
    if not cfg.bench_manifest_path.is_file():
        return {}, {}
    try:
        clips = {c.id: c for c in load_manifest(cfg.bench_manifest_path).clips}
        return clips, load_court_frames(cfg.bench_court_frames_path, clips)
    except ValueError as err:
        raise _unprocessable(err) from err


def _listed(cfg: Phase1Config, clip_id: str, frame: int | None = None) -> BenchClip:
    """The clip, if it has frames to annotate (and *frame* is one of them); 404 otherwise."""
    clips, frames = _bench(cfg)
    if clip_id not in frames:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"el clip {clip_id} no tiene fotogramas de pista que anotar")
    if frame is not None and frame not in frames[clip_id]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"el fotograma {frame} de {clip_id} no está en {cfg.bench_court_frames_path.name}")
    return clips[clip_id]


def _saved(cfg: Phase1Config, clip_id: str, frame: int) -> dict[str, tuple[float, float]]:
    try:
        return frame_points(cfg.bench_dir / ANNOTATIONS_SUBDIR / clip_id, frame=frame)
    except ValueError as err:  # a keypoints.json that is not valid JSON
        raise _unprocessable(err) from err


@router.get("/clips", response_model=list[BenchCourtClipResponse])
def list_clips(cfg: Phase1Config = Depends(config)) -> list[BenchCourtClipResponse]:  # noqa: B008
    """Every clip with frames to annotate: how many points each frame has and whether its picture is there."""
    clips, frames = _bench(cfg)
    return [
        BenchCourtClipResponse(
            clip_id=clip_id, width=clips[clip_id].width, height=clips[clip_id].height,
            frames=[BenchCourtFrameResponse(frame=f, points=len(_saved(cfg, clip_id, f)),
                                            extracted=court_frame_path(cfg.bench_dir, clip_id, f).is_file())
                    for f in listed],
        )
        for clip_id, listed in frames.items()
    ]


@router.get("/clips/{clip_id}/frames/{frame}/image", response_class=FileResponse)
def frame_image(clip_id: str, frame: int, cfg: Phase1Config = Depends(config)) -> FileResponse:  # noqa: B008
    """The picture of the frame, at full resolution (the points are in its pixels)."""
    _listed(cfg, clip_id, frame)
    path = court_frame_path(cfg.bench_dir, clip_id, frame)
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND,
                            detail=f"falta la imagen del fotograma {frame} de {clip_id}: "
                                   "ejecuta scripts/bench.py court-frames")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/clips/{clip_id}/frames/{frame}/points", response_model=CourtPoints)
def get_points(clip_id: str, frame: int, cfg: Phase1Config = Depends(config)) -> CourtPoints:  # noqa: B008
    _listed(cfg, clip_id, frame)
    return CourtPoints(points=_saved(cfg, clip_id, frame))


@router.put("/clips/{clip_id}/frames/{frame}/points", response_model=CourtPoints)
def save_points(clip_id: str, frame: int, body: CourtPoints,
                cfg: Phase1Config = Depends(config)) -> CourtPoints:  # noqa: B008
    """Replace the frame's points (none: the frame is removed); 422 if they cannot calibrate."""
    clip = _listed(cfg, clip_id, frame)
    try:
        save_court_frame(cfg.bench_dir / ANNOTATIONS_SUBDIR / clip_id, clip_id=clip_id, n_frames=clip.frames,
                         frame=frame, points=body.points)
    except ValueError as err:
        raise _unprocessable(err) from err
    return CourtPoints(points=_saved(cfg, clip_id, frame))


@router.post("/clips/{clip_id}/overlay", response_model=CourtOverlayResponse)
def overlay(clip_id: str, body: CourtPoints, cfg: Phase1Config = Depends(config)) -> CourtOverlayResponse:  # noqa: B008
    """The court the points define over the clip's frames, and which points disagree with the others."""
    clip = _listed(cfg, clip_id)
    checks = PreannotationConfig()
    try:
        drawn = court_overlay(body.points, width=clip.width, height=clip.height,
                              step_m=EvaluationConfig().court_overlay_step_m,
                              deviation_px=checks.court_node_deviation_px,
                              click_noise_px=checks.court_click_noise_px)
    except ValueError as err:
        raise _unprocessable(err) from err
    return CourtOverlayResponse(status=drawn.status, lines=drawn.lines, residuals=drawn.residuals,
                                deviating=drawn.deviating, check=drawn.check, unchecked=drawn.unchecked)
