"""The camera of a match, which is looked for in its video only once (#17): in a whole one it takes almost two minutes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from playreveal.camera.calibration import CourtNotFoundError, MatchCamera
from playreveal.camera.model import CameraViews
from playreveal.camera.video import calibrate_video
from playreveal.config import Phase1Config
from playreveal.court.court_models import CourtLineModel
from playreveal.court.matching import FrameFeatures
from playreveal.court.models import CourtSize
from playreveal.ingestion.video_reader import VideoReader
from playreveal.pipeline.work import read_arrays, write_arrays


def match_camera(
    video: VideoReader, cfg: Phase1Config, folder: Path, progress_cb: Callable[[int, int], None] | None = None
) -> MatchCamera:
    """The camera of the match in *video*: the one that an earlier analysis left in *folder* or, without it, the one that is
    found now. *progress_cb* is that of `calibrate_video`.

    Raises CourtNotFoundError if there is none, also when it was the earlier one that did not find it.
    """
    path = folder / "camera.npz"
    kept = read_arrays(path)
    if kept is None:
        kept = _looked_for(video, cfg, progress_cb)
        write_arrays(path, kept)
    if "why_not" in kept:
        raise CourtNotFoundError(str(kept["why_not"]))
    return _camera(kept, cfg)


def _looked_for(
    video: VideoReader, cfg: Phase1Config, progress_cb: Callable[[int, int], None] | None
) -> dict[str, np.ndarray]:
    """What is worth keeping of the search: the camera or why there is none."""
    lines = CourtLineModel(cfg.court_models.line_weights, cfg.court_models, cfg.device)
    try:
        return _arrays(calibrate_video(video, lines, cfg, progress_cb))
    except CourtNotFoundError as why:
        return {"why_not": np.array(str(why))}


def _arrays(camera: MatchCamera) -> dict[str, np.ndarray]:
    views, features = camera.views, camera.features
    return {
        "members": np.array(camera.members), "score": np.array(camera.score),
        "points": np.concatenate([one.points for one in features]),
        "descriptors": np.concatenate([one.descriptors for one in features]),
        "ends": np.cumsum([len(one.points) for one in features]),  # of those of each keyframe
        "rotations": views.rotations, "focals": views.focals, "position": views.position,
        "lens": np.array(views.lens), "size": np.array(views.size), "court": np.array(views.court),
        **({} if camera.hidden is None else {"hidden": camera.hidden}),
    }


def _camera(kept: Mapping[str, np.ndarray], cfg: Phase1Config) -> MatchCamera:
    points, descriptors = (np.split(kept[name], kept["ends"][:-1]) for name in ("points", "descriptors"))
    width, height = kept["size"].tolist()
    return MatchCamera(
        kept["members"].tolist(), [FrameFeatures(*one) for one in zip(points, descriptors, strict=True)],
        CameraViews(kept["rotations"], kept["focals"], kept["position"], float(kept["lens"]), (width, height),
                    CourtSize(*kept["court"].tolist())),
        float(kept["score"]), kept.get("hidden"), cfg.camera, cfg.court_tracking)
