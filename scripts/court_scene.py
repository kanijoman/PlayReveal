"""Put a court in a hall that does not exist (#188): seen from another place in the stands, with something else behind
it, with people on it, and as a broadcast leaves the picture."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling helpers, also when loaded by path

from court_floor import area_mask  # noqa: E402
from court_shots import Picture, Shot  # noqa: E402

from playreveal.config import CameraConfig  # noqa: E402
from playreveal.court.models import COURT_LENGTH_M, COURT_WIDTH_M  # noqa: E402

_TARGETS_M = ((1.0, 27.0), (2.0, 13.0), (0.0, 1.5))  # what a camera of a match looks at
_WIDE_M = (9.0, 30.0)  # of court across its picture
_AROUND_M = 15.0  # of the halves of the hall that each camera of an instant takes
_LEAST_DEPTH_M = 0.5


@dataclass(frozen=True)
class Camera:
    """One without lens, in the axes of `playreveal.camera.model`; pixels as OpenCV numbers them."""

    rotation: np.ndarray  # world to camera
    position: np.ndarray  # m
    focal: float  # px
    middle: np.ndarray  # px

    def floor(self) -> np.ndarray:
        """Its homography: court metres -> pixels, with the depth in metres."""
        inside = np.array([[self.focal, 0, self.middle[0]], [0, self.focal, self.middle[1]], [0, 0, 1.0]])
        return np.asarray(inside @ np.column_stack([self.rotation[:, :2], -self.rotation @ self.position]))

    def see(self, point: Sequence[float]) -> np.ndarray | None:
        """Where it sees a point of the hall; None if behind it."""
        ray = self.rotation @ (np.asarray(point, float) - self.position)
        return np.asarray(ray[:2] / ray[2] * self.focal + self.middle) if ray[2] > _LEAST_DEPTH_M else None


def aimed_camera(position: np.ndarray, target: np.ndarray, focal: float, size: tuple[int, int], roll_deg: float = 0.0) -> Camera:
    """A camera there with *target* in the middle of a picture of *size*."""
    ahead = (target - position) / np.linalg.norm(target - position)
    right = np.cross(ahead, (0, 0, 1.0))
    right = right / np.linalg.norm(right)
    cos, sin = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
    level = np.stack([right, np.cross(ahead, right), ahead])
    return Camera(np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.0]]) @ level, position, focal, np.array(size) / 2 - 0.5)


def random_camera(rng: np.random.Generator, size: tuple[int, int]) -> Camera:
    """One that could be that of a match: where the product looks for it, and as close or as wide as they are."""
    cfg = CameraConfig()
    position, target = (rng.uniform(*np.array(ranges).T) for ranges in (cfg.camera_ranges_m, _TARGETS_M))
    focal = np.clip(np.linalg.norm(target - position) / rng.uniform(*_WIDE_M), *cfg.camera_focals) * size[0]
    return aimed_camera(position, target, float(focal), size, roll_deg=rng.normal(0, 1.5))


@dataclass(frozen=True)
class JoinedViews:
    """The floor of a shot from another camera."""

    floor: np.ndarray  # BGR
    unknown: np.ndarray  # bool: no camera saw what is there
    people: np.ndarray  # bool: somebody was in front, and lies flat on this floor


def join_views(shot: Shot, to_image: np.ndarray, shape: tuple[int, int]) -> JoinedViews:
    """What the cameras of an instant saw of the floor, each its half of the court and what the others did not."""
    floor, known, people = np.zeros((*shape, 3), np.uint8), np.zeros(shape, bool), np.zeros(shape, bool)
    for picture in shot.pictures:
        way, source = to_image @ np.linalg.inv(picture.to_image), picture.read()
        seen = _warped(np.full(source.shape[:2], 255, np.uint8), way, shape) > 0
        mine = seen & (~known | _its_half(picture, to_image, shape))
        floor[mine] = cv2.warpPerspective(source, way, shape[::-1], flags=cv2.INTER_LINEAR)[mine]
        people[mine] = _warped(picture.read_hidden(), way, shape)[mine] > 0
        known |= seen
    return JoinedViews(floor, ~known, people)


def _warped(mask: np.ndarray, way: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.asarray(cv2.warpPerspective(mask, way, shape[::-1], flags=cv2.INTER_NEAREST))


def _its_half(picture: Picture, to_image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The half of the court that a picture looks at, and all there is around it."""
    height, width = picture.read().shape[:2]
    x, _, depth = np.linalg.inv(picture.to_image) @ np.array([width / 2, height * 0.6, 1.0])
    middle = COURT_LENGTH_M / 2
    end = -_AROUND_M if x / depth < middle else COURT_LENGTH_M + _AROUND_M
    ring = [(end, -_AROUND_M), (middle, -_AROUND_M), (middle, COURT_WIDTH_M + _AROUND_M), (end, COURT_WIDTH_M + _AROUND_M)]
    return area_mask(shape, to_image, ring) > 0


def raise_walls(picture: np.ndarray, to_image: np.ndarray, rng: np.random.Generator, shots: Sequence[Shot]) -> np.ndarray:
    """End the floor somewhere beyond the far sideline and the ends, in place; True where it is no longer seen."""
    height, width = picture.shape[:2]
    rows, columns = np.mgrid[0:height, 0:width].astype(np.float32)
    back = np.linalg.inv(to_image).astype(np.float32)
    x, y, front = (row[0] * columns + row[1] * rows + row[2] for row in back)  # front: 1 / depth, negative over the horizon
    far, end = COURT_WIDTH_M + rng.uniform(1.2, 7), rng.uniform(2, 9)
    seen = (front > 0) & (y < far * front) & (x > -end * front) & (x < (COURT_LENGTH_M + end) * front)
    picture[~seen] = _wall(rng, shots, (height, width))[~seen]
    return np.asarray(~seen)


def _wall(rng: np.random.Generator, shots: Sequence[Shot], shape: tuple[int, int]) -> np.ndarray:
    """The stands of any hall, or a wall with boards, posts and letters: edges that are not lines of a court."""
    if rng.random() < 0.5:
        source = shots[rng.integers(len(shots))].pictures[0].read()
        top = source[: max(40, int(source.shape[0] * rng.uniform(0.2, 0.4)))]
        left = rng.integers(0, max(1, top.shape[1] - 400))
        return np.asarray(cv2.resize(top[:, left : left + rng.integers(400, 1400)], shape[::-1]))
    wall = np.full((*shape, 3), rng.integers(20, 230, 3), np.uint8)
    for _ in range(rng.integers(6, 40)):
        x, y = int(rng.integers(-50, shape[1])), int(rng.integers(-20, shape[0]))
        w, h = (int(side) for side in rng.integers(4, 500, 2) // (1, rng.integers(1, 12)))
        cv2.rectangle(wall, (x, y), (x + w, y + h), _any_colour(rng), -1 if rng.random() < 0.7 else int(rng.integers(1, 6)))
        if rng.random() < 0.3:
            word = "".join(chr(letter) for letter in rng.integers(65, 91, 8))
            cv2.putText(wall, word, (x, y + h), int(rng.integers(0, 4)), rng.uniform(0.4, 3), _any_colour(rng), int(rng.integers(1, 6)))
    return wall


def _any_colour(rng: np.random.Generator) -> tuple[int, ...]:
    return tuple(int(v) for v in rng.integers(0, 256, 3))


def stand_people(
    picture: np.ndarray, camera: Camera, window: np.ndarray, people: Sequence[Path], rng: np.random.Generator
) -> np.ndarray:
    """Put some *people* on the court, the farthest first, in place; 255 where they are. *window*: camera -> picture."""
    hidden = np.zeros(picture.shape[:2], np.uint8)
    spots = [rng.uniform((-1, -1.5), (COURT_LENGTH_M + 1, COURT_WIDTH_M + 1.5)) for _ in range(rng.integers(3, 16))]
    for x, y in sorted(spots, key=lambda spot: -spot[1]):
        feet, head = camera.see((x, y, 0)), camera.see((x, y, rng.uniform(1.7, 2.1)))
        if feet is None or head is None:
            continue
        feet, head = (window[:2, :2] @ p + window[:2, 2] for p in (feet, head))
        if 12 < feet[1] - head[1] < 1.5 * picture.shape[0]:
            person = cv2.imdecode(np.fromfile(people[rng.integers(len(people))], np.uint8), cv2.IMREAD_UNCHANGED)
            _paste(picture, hidden, person[:, ::-1] if rng.random() < 0.5 else person, feet, int(feet[1] - head[1]))
    return hidden


def _paste(picture: np.ndarray, hidden: np.ndarray, person: np.ndarray, feet: np.ndarray, tall: int) -> None:
    """One person cut out (BGRA), *tall* pixels high, with the feet there."""
    wide = max(3, round(person.shape[1] * tall / person.shape[0]))
    person = cv2.resize(person, (wide, tall), interpolation=cv2.INTER_AREA)
    left, top = int(feet[0] - wide / 2), int(feet[1] - tall)
    x, y = max(0, left), max(0, top)
    part = person[y - top : max(0, picture.shape[0] - top), x - left : max(0, picture.shape[1] - left)]
    solid, here = part[..., 3] > 127, (slice(y, y + part.shape[0]), slice(x, x + part.shape[1]))
    picture[here][solid] = part[..., :3][solid]
    hidden[here][solid] = 255


def degrade(picture: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The light, the camera and the compression of a broadcast."""
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.normal(0, 5)) % 180
    hsv[..., 1] *= rng.uniform(0.5, 1.5)
    hsv[..., 2] = 255 * (hsv[..., 2] / 255) ** rng.uniform(0.6, 1.5) * rng.uniform(0.65, 1.25) + rng.uniform(-15, 25)
    out = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.5:
        smaller = cv2.resize(out, None, fx=(zoom := rng.uniform(0.45, 0.95)), fy=zoom, interpolation=cv2.INTER_AREA)
        out = cv2.resize(smaller, out.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.3:
        out = (out + rng.normal(0, rng.uniform(1, 7), out.shape)).clip(0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 90))])[1], cv2.IMREAD_COLOR)
    return np.asarray(out)
