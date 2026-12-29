"""What an analysis leaves done in the folder of its results, for the next one of the same video to go on from there (#17).

Each stage that takes long has a folder there, with a name that comes from all that what it finds depends on: the video, the
weights, the libraries, and the settings and the code that it reads. When any of them changes the folder is another one, still
empty, so that nothing old passes for new.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from importlib import metadata
from io import BytesIO
from pathlib import Path
from typing import NamedTuple, TypeVar

import numpy as np
import polars as pl

from playreveal.config import Phase1Config
from playreveal.detection.factory import detector_weights
from playreveal.identification.looks import WEIGHTS_FILE
from playreveal.utils.atomic import write_bytes_atomic

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]  # where the package is
_T = TypeVar("_T")


class Stage(NamedTuple):
    name: str
    code: tuple[str, ...]  # the modules where it is, to which those that they import are added
    later: frozenset[str]  # settings that only the steps after it read: any other, and any new one, counts as one of its own


_AFTER_TRACKING = frozenset({
    "homography_points_path", "calibration", "max_missing_frame_ratio",
    "motion", "ball_contact", "ball_interp_max_gap_s", "ball_interp_max_speed_ms", "min_track_frames", "drop_out_of_play", "play_filter",
    "proximity_max_distance_m", "proximity_max_gap_s", "teams",
    "min_players_per_frame", "quality_max_low_coverage_ratio", "quality_min_avg_confidence", "quality_max_lost_ratio",
    "color_sample_frames", "jersey_region_ratio", "n_team_clusters", "min_jersey_region_px", "jersey_color",
    "output_dir", "max_upload_bytes", "bench_dir", "bench_manifest_path", "bench_court_frames_path", "bench_people_path",
})

# Looking for the camera of the match and going through its video.
WATCHING = Stage(
    "watching", ("playreveal.detection.factory", "playreveal.pipeline.match_camera", "playreveal.pipeline.watching"),
    _AFTER_TRACKING | {"tracker_max_age", "tracker_min_hits", "tracker_matching_threshold", "track_activation_threshold"})
# Following everyone who was seen in it.
TRACKING = Stage("tracking", ("playreveal.tracking.tracker",), _AFTER_TRACKING)


class WorkFolders(NamedTuple):
    """Where each stage leaves what it finds."""

    watching: Path
    tracking: Path

    def clear(self) -> None:
        """Delete all that there is, so that it is done again."""
        shutil.rmtree(self.watching.parent, ignore_errors=True)

    def tidy(self) -> None:
        """Delete what was found with other settings, or by other versions of the code: a match takes half a gigabyte."""
        for other in self.watching.parent.glob("*"):
            if other not in self:
                shutil.rmtree(other, ignore_errors=True)


def work_folders(results: Path, video: Path, cfg: Phase1Config) -> WorkFolders:
    """Those of an analysis of that *video* with *cfg* that leaves its results in the folder *results*."""
    files = [video, *detector_weights(cfg), cfg.court_models.line_weights, cfg.looks.weights / WEIGHTS_FILE, cfg.looks.learnt]
    libraries = sorted(f"{library.name} {library.version}" for library in metadata.distributions())
    watching = _key(WATCHING, cfg, [*map(_stamp, files), *libraries])
    return WorkFolders(*(results / "work" / f"{stage.name}-{key}" for stage, key in (
        (WATCHING, watching), (TRACKING, _key(TRACKING, cfg, [watching])))))


def _key(stage: Stage, cfg: Phase1Config, given: list[str]) -> str:
    """What tells a stage done with *cfg*, and with what it is *given*, from any other."""
    digest = hashlib.sha256(json.dumps([*given, cfg.model_dump_json(exclude=set(stage.later))]).encode())
    for module, text in sorted(code_of(stage.code).items()):
        digest.update(module.encode() + text)
    return digest.hexdigest()[:16]


def _stamp(file: Path) -> str:
    """What changes when the file is another one, without reading it: a match is of 10 GB."""
    try:
        about = file.stat()
    except FileNotFoundError:
        return f"{file.name}: none"
    return f"{file.name}: {about.st_size} bytes, {about.st_mtime_ns}"


def code_of(modules: Iterable[str]) -> dict[str, bytes]:
    """The text of those modules and of all of ours that they import, one after the other. Except the settings, of which it
    is the values that count."""
    found: dict[str, bytes] = {}
    pending = list(modules)
    while pending:
        name = pending.pop()
        path = _ROOT.joinpath(*name.split("."))
        file = next((file for file in (path.with_suffix(".py"), path / "__init__.py") if file.is_file()), None)
        if file is not None and name not in found and not name.startswith("playreveal.config"):
            found[name] = file.read_bytes()
            pending += _imported(found[name])
    return found


def _imported(text: bytes) -> Iterator[str]:
    """What a module imports, at its top or when it is needed: of `from a import b`, both, as b may be a module of a."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{thing.name}" for thing in node.names)
        elif isinstance(node, ast.Import):
            yield from (thing.name for thing in node.names)


def write_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    content = BytesIO()
    np.savez_compressed(content, **arrays)  # type: ignore[arg-type]  # numpy takes them for its own allow_pickle
    _write(path, content)


def write_table(path: Path, table: pl.DataFrame) -> None:
    content = BytesIO()
    table.write_parquet(content)
    _write(path, content)


def _write(path: Path, content: BytesIO) -> None:
    """Leave the file whole or not at all. An analysis that cannot do it (a full disk) goes on without it."""
    try:
        write_bytes_atomic(path, content.getvalue())
    except OSError as why:
        logger.warning("%s is not kept, and would have to be done again: %s", path, why)


def read_arrays(path: Path) -> dict[str, np.ndarray] | None:
    """What `write_arrays` left there, or None: it has to be done."""
    def read(content: BytesIO) -> dict[str, np.ndarray]:
        with np.load(content, allow_pickle=False) as arrays:
            return dict(arrays)

    return _read(path, read)


def read_table(path: Path) -> pl.DataFrame | None:
    """What `write_table` left there, or None: it has to be done."""
    return _read(path, pl.read_parquet)


def _read(path: Path, read: Callable[[BytesIO], _T]) -> _T | None:
    """Nothing keeps the file open afterwards: Windows would not let it be replaced nor deleted."""
    try:
        return read(BytesIO(path.read_bytes()))
    except FileNotFoundError:
        return None
    except Exception as why:  # noqa: BLE001 (whatever is wrong with it, it can be done again)
        logger.warning("%s cannot be read, so it is done again: %s", path, why)
        return None
