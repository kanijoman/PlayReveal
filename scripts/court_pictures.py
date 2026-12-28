"""Pictures for the court line model to learn from (#188), in the format of scripts/court_shots.py.

    python scripts/court_pictures.py deepsport data/external/deepsport data/court-lines/deepsport
    python scripts/court_pictures.py bench data/court-lines/bench [--clips ...] [--pictures 24]

The first are the calibrated ones of DeepSportRadar, 15 French halls. The second, those of our own bench: the camera of
each clip is found from the points of the court that a person marked in a few of its frames, so the halls whose lines
the model does not see yet teach it too. In a clip without marks it is the one that the analysis finds by itself, if it
is found beyond doubt. Needs the RF-DETR weights and downloads SAM 2.1 the first time. The pictures of DeepSportRadar
that are already there are not made again: remove the folder to begin anew. Those of a clip are, and none of the
previous ones is left, nor when its court is no longer found.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from console_output import make_output_safe  # noqa: E402
from court_shots import PEOPLE, has_picture, remove_pictures, save_picture  # noqa: E402
from deepsport import DeepSportView, iter_views  # noqa: E402
from people_masks import Finder, load_finder  # noqa: E402

from playreveal.camera.calibration import CourtNotFoundError, MatchCamera, calibrate_match  # noqa: E402
from playreveal.camera.marked import FrameMarks, calibrate_marked  # noqa: E402
from playreveal.camera.model import PIXEL_MIDDLE, CameraViews, bend, spread_views  # noqa: E402
from playreveal.camera.video import keyframe_numbers  # noqa: E402
from playreveal.config import Phase1Config, get_config  # noqa: E402
from playreveal.court.court_models import PAD_GREY, CourtLineModel  # noqa: E402
from playreveal.court.landmarks import LANDMARKS_BY_ID  # noqa: E402
from playreveal.court.matching import grey_picture  # noqa: E402
from playreveal.court.models import OFFICIAL_COURT  # noqa: E402
from playreveal.evaluation.annotations import load_annotation  # noqa: E402
from playreveal.evaluation.bench import ANNOTATIONS_SUBDIR, CLIPS_SUBDIR, BenchClip, load_manifest  # noqa: E402
from playreveal.evaluation.court_annotation import court_frame_path, extract_court_frames  # noqa: E402
from playreveal.ingestion.video_reader import VideoReader, VideoReadError  # noqa: E402

_WIDEST = 1920  # px: the model looks at them no larger
_THREADS = 8
_PLAYER_IDS = (1000, 3000)  # of the people on the court, in the masks of DeepSportRadar
_CUT_OUT_TALL, _CUT_OUT_SHAPE = 110, (1.4, 5.0)  # px high at least, and height over width, of who is worth cutting out

# Of the court lines in view, the share that must be where the camera found says, to learn from it: in the bench, those
# found so well were 0.1 m off at most on average, and the hall whose court has another size did not get there (#176).
_SURE = 0.7

Points = Mapping[str, tuple[float, float]]
LineSight = Callable[[np.ndarray], np.ndarray]  # a BGR picture -> its court lines, as `CourtLineModel.labels` gives them


def _smaller(picture: np.ndarray) -> tuple[np.ndarray, float]:
    """No wider than the model looks at them, and the zoom."""
    zoom = min(1.0, _WIDEST / picture.shape[1])
    return cv2.resize(picture, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA) if zoom < 1 else picture, zoom


def _mask_like(mask: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """*mask* (true or not) as 0 or 255, of the size of *picture*."""
    size = (picture.shape[1], picture.shape[0])
    return np.asarray(cv2.resize((mask > 0).astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST))


def _deepsport_picture(view: DeepSportView, out: Path, find_people: Finder) -> None:
    whole = cv2.undistort(cv2.imread(str(view.image_path)), view.K, view.kc)
    picture, zoom = _smaller(whole)
    ids = _who_is_who(view)
    middle = (zoom - 1) / 2  # of the first pixel, once smaller
    to_image = np.array([[zoom, 0, middle], [0, zoom, middle], [0, 0, 1.0]]) @ view.court_to_image()
    hidden = _mask_like(ids, picture) if ids.any() else find_people(picture)
    _cut_out(whole, ids, out / PEOPLE, f"{view.arena}_{_name(view)}")
    save_picture(out, view.arena, _name(view), picture, hidden, to_image, instant=view.instant)


def _name(view: DeepSportView) -> str:
    return f"{view.instant}_{view.camera}"


def _who_is_who(view: DeepSportView) -> np.ndarray:
    """The person that each pixel is of, as the dataset numbers them, without the lens; all 0 if it does not say."""
    ids = cv2.imread(str(view.people_path), cv2.IMREAD_UNCHANGED) if view.people_path.is_file() else None
    if ids is None:
        return np.zeros(view.size[::-1], np.int32)
    maps = cv2.initUndistortRectifyMap(view.K, view.kc, None, view.K, view.size, cv2.CV_32FC1)
    return cv2.remap(ids.astype(np.float32), *maps, cv2.INTER_NEAREST).astype(np.int32)


def _cut_out(picture: np.ndarray, ids: np.ndarray, folder: Path, name: str) -> None:
    """The people who are seen from head to feet, to put them on other floors."""
    for person in np.unique(ids[(ids > _PLAYER_IDS[0]) & (ids < _PLAYER_IDS[1])]):
        x, y, w, h = cv2.boundingRect((ids == person).astype(np.uint8))
        if h >= _CUT_OUT_TALL and _CUT_OUT_SHAPE[0] < h / w < _CUT_OUT_SHAPE[1] and y + h < picture.shape[0] - 5:
            folder.mkdir(parents=True, exist_ok=True)
            alpha = (ids[y : y + h, x : x + w] == person).astype(np.uint8) * 255
            cv2.imencode(".png", np.dstack([picture[y : y + h, x : x + w], alpha]))[1].tofile(folder / f"{name}_{person}.png")


def _deepsport(args: argparse.Namespace, find_people: Finder) -> int:
    views, one_at_a_time = list(iter_views(args.source)), Lock()
    left = [view for view in views if not has_picture(args.out, view.arena, _name(view))]

    def find(picture: np.ndarray) -> np.ndarray:
        with one_at_a_time:
            return find_people(picture)

    with ThreadPoolExecutor(_THREADS) as pool:
        done = pool.map(lambda view: _deepsport_picture(view, args.out, find), left)
        for _ in tqdm(done, total=len(left), unit="imagen", mininterval=5):
            pass
    print(f"{len(views)} imágenes en {args.out}, {len(views) - len(left)} de ellas de antes")
    return 0 if views else 1


def without_lens(picture: np.ndarray, hidden: np.ndarray, view: CameraViews) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The picture as a camera without lens would take it, with what is hidden (255; also where there is no picture),
    and its homography (court metres -> pixels). *view*: the camera, at the analysis size."""
    height, width = picture.shape[:2]
    middle = np.array([width, height]) / 2
    rows, columns = np.mgrid[0:height, 0:width]
    pixels = np.stack([columns, rows], axis=-1) + PIXEL_MIDDLE - middle
    where = (bend(pixels, view.lens, width) + middle - PIXEL_MIDDLE).astype(np.float32)
    straight = cv2.remap(picture, where, None, cv2.INTER_LINEAR, borderValue=(PAD_GREY,) * 3)
    focal, (x, y) = float(view.focals[0]) * width / view.size[0], middle - PIXEL_MIDDLE
    rotation = view.rotations[0]
    to_image = np.array([[focal, 0, x], [0, focal, y], [0, 0, 1.0]]) @ np.column_stack([rotation[:, :2], -rotation @ view.position])
    return straight, cv2.remap(hidden, where, None, cv2.INTER_NEAREST, borderValue=255), to_image


def _keyframes(clip: BenchClip, marked: Mapping[int, Points], bench_dir: Path, cfg: Phase1Config) -> dict[int, np.ndarray]:
    """The pictures that the clip would be calibrated with and those that were marked, by their number (from 1)."""
    path = bench_dir / CLIPS_SUBDIR / clip.file
    video = VideoReader(path)
    numbers = keyframe_numbers(video.metadata.total_frames, video.metadata.fps, cfg.camera)
    pictures = {number + 1: picture for number, picture in video.pictures_at(numbers)}
    extract_court_frames(path, marked, bench_dir, clip_id=clip.id, fps=clip.fps)
    for frame in marked:
        pictures[frame] = cv2.imdecode(np.fromfile(court_frame_path(bench_dir, clip.id, frame), np.uint8), cv2.IMREAD_COLOR)
    return dict(sorted(pictures.items()))


class OtherCourtError(CourtNotFoundError):
    """The court is found, but it is not one of 28 x 15 m."""


def _camera_found(pictures: Mapping[int, np.ndarray], see_lines: LineSight, sure: float, cfg: Phase1Config) -> MatchCamera:
    """The one that the analysis finds by itself. Raises CourtNotFoundError when it is not beyond doubt."""
    grays = [grey_picture(picture, cfg.court_tracking) for picture in pictures.values()]
    camera = calibrate_match(grays, [see_lines(picture) for picture in pictures.values()], cfg.camera, cfg.court_tracking)
    if camera.views.court != OFFICIAL_COURT:  # the pictures are labelled with the lines of an official one (#191)
        raise OtherCourtError("su pista no mide 28 × 15 m, sino {:.1f} × {:.1f}: no sirve para aprender".format(*camera.views.court))
    if camera.score < sure:
        raise CourtNotFoundError(f"solo el {camera.score:.0%} de las líneas de la pista queda en su sitio")
    return camera


def _camera_marked(pictures: Mapping[int, np.ndarray], marked: Mapping[int, Points], cfg: Phase1Config) -> MatchCamera:
    grays = [grey_picture(picture, cfg.court_tracking) for picture in pictures.values()]
    height, width = next(iter(pictures.values())).shape[:2]
    zoom = np.array(grays[0].shape[::-1]) / (width, height)
    marks = {}
    for i, frame in enumerate(pictures):
        if points := marked.get(frame):
            court = np.array([[LANDMARKS_BY_ID[mark].x_m, LANDMARKS_BY_ID[mark].y_m] for mark in points])
            marks[i] = FrameMarks(court, (np.array(list(points.values()), float) + PIXEL_MIDDLE) * zoom)
    return calibrate_marked(grays, marks, cfg.camera, cfg.court_tracking)


def _save_views(
    clip: BenchClip, pictures: Mapping[int, np.ndarray], camera: MatchCamera, args: argparse.Namespace, find_people: Finder
) -> None:
    """Pictures of every way that the camera looked. Clips of the same match are the same hall."""
    frames, rows = list(pictures), spread_views(camera.views, args.pictures)
    remove_pictures(args.out, clip.game_id, clip.id)  # those of another camera
    for row in tqdm(rows, desc=clip.id, unit="imagen", mininterval=5):
        frame = frames[camera.members[row]]
        picture, _ = _smaller(pictures[frame])
        burnt = _mask_like(np.zeros((1, 1)) if camera.hidden is None else camera.hidden, picture)
        straight, hidden, to_image = without_lens(picture, burnt, camera.views.take([row]))
        save_picture(args.out, clip.game_id, f"{clip.id}_{frame:05d}", straight, np.maximum(hidden, find_people(straight)), to_image)
    x, y, z = camera.views.position
    print(f"{clip.id}: {len(rows)} imágenes, cámara en ({x:.1f}, {y:.1f}, {z:.1f}) m, encaje {camera.score:.0%}")


def _marks_of(clip: BenchClip, bench_dir: Path) -> dict[int, Points]:
    """The points of the court marked in the frames of a clip; nothing if nobody has annotated it yet."""
    try:
        annotation = load_annotation(bench_dir / ANNOTATIONS_SUBDIR / clip.id, clip_id=clip.id, n_frames=clip.frames)
    except FileNotFoundError:
        return {}
    return {frame: points for frame, points in annotation.keypoints.items() if points}


def _bench(args: argparse.Namespace, find_people: Finder, see_lines: LineSight) -> int:
    cfg, failures = get_config(), 0
    for clip in load_manifest(args.manifest).clips:
        if args.clips and clip.id not in args.clips:
            continue
        marked = _marks_of(clip, args.bench_dir)
        try:
            pictures = _keyframes(clip, marked, args.bench_dir, cfg)
            camera = _camera_marked(pictures, marked, cfg) if marked else _camera_found(pictures, see_lines, args.sure, cfg)
            _save_views(clip, pictures, camera, args, find_people)
        except (CourtNotFoundError, FileNotFoundError) as err:  # the latter, of the weights of the line model
            failures += bool(marked)
            if isinstance(err, CourtNotFoundError) and (gone := remove_pictures(args.out, clip.game_id, clip.id)):
                print(f"{clip.id}: retiradas sus {gone} imágenes de antes")
            advice = "" if isinstance(err, OtherCourtError) else "; anota su pista para aprender de él"
            print(f"FALLO {clip.id}: {err}" if marked else f"OMITIDO {clip.id}: {err}{advice}")
        except VideoReadError as err:
            failures += 1
            print(f"FALLO {clip.id}: {err}")
    return 1 if failures else 0


def _parser() -> argparse.ArgumentParser:
    cfg = get_config()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sources = parser.add_subparsers(dest="kind", required=True)
    deepsport = sources.add_parser("deepsport", help="those of DeepSportRadar")
    deepsport.add_argument("source", type=Path, help="folder with one folder per arena")
    bench = sources.add_parser("bench", help="those of the clips of the bench")
    bench.add_argument("--bench-dir", type=Path, default=cfg.bench_dir)
    bench.add_argument("--manifest", type=Path, default=cfg.bench_manifest_path)
    bench.add_argument("--clips", nargs="*", help="clip ids (default: all of them)")
    bench.add_argument("--pictures", type=int, default=24, help="of each clip")
    bench.add_argument("--sure", type=float, default=_SURE,
                       help="share of the court lines that must be in their place in a clip without marks")
    for source in (deepsport, bench):
        source.add_argument("out", type=Path)
    return parser


def main(argv: list[str] | None = None, find_people: Finder | None = None, see_lines: LineSight | None = None) -> int:
    make_output_safe()
    args, cfg = _parser().parse_args(argv), get_config()
    find_people = find_people or load_finder(cfg)
    if args.kind == "deepsport":
        return _deepsport(args, find_people)
    models = cfg.court_models
    return _bench(args, find_people, see_lines or CourtLineModel(models.line_weights, models, cfg.device).labels)


if __name__ == "__main__":
    sys.exit(main())
