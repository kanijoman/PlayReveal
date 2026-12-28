"""Pictures for the court line model (#188): from DeepSportRadar and from the bench (scripts/court_pictures.py), with the
people in them cut out (scripts/people_masks.py)."""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import court_pictures  # noqa: E402
import court_shots  # noqa: E402
import deepsport  # noqa: E402
import people_masks  # noqa: E402

from playreveal.camera.model import CameraViews, project  # noqa: E402
from playreveal.config import CourtModelsConfig  # noqa: E402
from playreveal.court.court_models import CourtLineModel  # noqa: E402
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID  # noqa: E402
from playreveal.court.models import OFFICIAL_COURT, CourtSize  # noqa: E402
from playreveal.detection.failures import FailureTally  # noqa: E402
from playreveal.detection.models import BoundingBox, Detection, DetectionBatch, DetectionClass  # noqa: E402
from playreveal.evaluation.annotations import ClipAnnotation, save_annotation  # noqa: E402
from playreveal.evaluation.bench import (  # noqa: E402
    BenchManifest,
    ClipKind,
    load_manifest,
    register_clip,
    save_manifest,
)
from playreveal.ingestion.preprocessor import ProcessedFrame  # noqa: E402
from tests.unit.camera_scene import SIZE, line_labels, panning_camera, pictures_of  # noqa: E402

# A real DeepSportRadar calibration (Blois, view 1).
_CALIBRATION = {
    "view_index": 1,
    "KK": [1863.12793, 0.0, 811.5, 0.0, 1863.12793, 616.5, 0.0, 0.0, 1.0],
    "R": [0.919742, -0.39219, 0.016209, 0.161262, 0.415188, 0.895329, -0.357869, -0.820857, 0.445111],
    "T": [-212.795746, -392.765686, 3203.063721],
    "kc": [-0.1, 0.05, 0.0, 0.0, 0.0],
    "img_width": 1624,
    "img_height": 1234,
}
_PERSON = (slice(500, 800), slice(700, 820))


def _write_view(root: Path, arena: str, stem: str, *, humans: bool = False) -> None:
    folder = root / arena / "24330"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps({"calibration": _CALIBRATION}), encoding="utf-8")
    picture = np.full((1234, 1624, 3), 90, np.uint8)
    picture[_PERSON] = (20, 20, 200)
    cv2.imwrite(str(folder / f"{stem}_0.png"), picture)
    if humans:
        ids = np.zeros((1234, 1624), np.uint16)
        ids[_PERSON] = 1004  # as the dataset numbers the players
        cv2.imwrite(str(folder / f"{stem}_humans.png"), ids)


def _reddish(bgr: np.ndarray) -> np.ndarray:
    """In place of the models: whoever is in a picture of these is red."""
    return np.where(bgr[..., 2].astype(int) - bgr[..., 0] > 100, 255, 0).astype(np.uint8)


class _FakeDetector:
    """The contract of the product's: a frame in which it fails is an empty batch, and it counts."""

    def __init__(self, found: list[Detection]) -> None:
        self.found, self.broken, self.failures = found, False, FailureTally()

    def detect(self, frame: ProcessedFrame) -> DetectionBatch:
        self.failures.record(RuntimeError("no memory") if self.broken else None)
        return DetectionBatch(frame_idx=0, timestamp_ms=0.0, detections=[] if self.broken else self.found)


class TestPeopleMasks:
    def _cut(self, crops: list[tuple[int, int]]) -> people_masks.Cut:
        def cut(rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
            crops.append(rgb.shape[:2])
            masks = np.zeros((len(boxes), *rgb.shape[:2]), bool)
            for mask, (x0, y0, x1, y1) in zip(masks, boxes.astype(int), strict=True):
                mask[y0:y1, x0:x1] = True
                mask[:5, :5] = True  # a stain far from the person
            return masks

        return cut

    def test_each_person_is_cut_out_once_and_in_place(self) -> None:
        boxes = np.array([[100, 200, 140, 300], [1750, 700, 1800, 860], [955, 100, 990, 220], [600, 50, 1500, 1000]], float)
        crops: list[tuple[int, int]] = []
        mask = people_masks.people_mask(np.zeros((1080, 1920, 3), np.uint8), boxes, self._cut(crops))
        expected = np.zeros((1080, 1920), bool)
        for x0, y0, x1, y1 in boxes.astype(int):
            expected[y0:y1, x0:x1] = True
        assert np.array_equal(mask > 0, expected)  # without the stains
        assert (1080, 1920) in crops and min(h for h, _ in crops) < 1080  # up close, but whoever does not fit in a tile

    def test_the_people_that_the_detector_finds_are_those_cut_out(self) -> None:
        """Not the ball. And a picture in which it fails is not one without people: lines would be learnt over them."""
        batch = [Detection(frame_idx=0, timestamp_ms=0.0, confidence=0.9, detection_class=kind,
                           bbox=BoundingBox(x_min=x, y_min=50, x_max=x + 40, y_max=150))
                 for x, kind in ((100.0, DetectionClass.PLAYER), (300.0, DetectionClass.BALL))]
        detector = _FakeDetector(batch)
        find = people_masks.finder_of(detector, self._cut([]))
        mask = find(np.zeros((400, 600, 3), np.uint8))
        assert mask[60:140, 110:130].all() and not mask[:, 200:].any()
        detector.broken = True
        with pytest.raises(RuntimeError):
            find(np.zeros((400, 600, 3), np.uint8))

    def test_nobody(self) -> None:
        assert not people_masks.people_mask(np.zeros((400, 600, 3), np.uint8), np.empty((0, 4)), self._cut([])).any()


class TestDeepSport:
    def test_a_picture_without_lens_with_its_homography_and_the_people_of_the_dataset(self, tmp_path: Path) -> None:
        source, out = tmp_path / "ds", tmp_path / "out"
        _write_view(source, "KS-FR-BLOIS", "camcourt1_1", humans=True)
        court_pictures.main(["deepsport", str(source), str(out)], find_people=_reddish)
        (shot,) = court_shots.load_shots(out)
        picture = shot.pictures[0]
        near, far = (picture.to_image @ [14.0, y, 1.0] for y in (0.0, 15.0))
        assert near[1] / near[2] > far[1] / far[2] and far[2] > near[2] > 0  # y = 15 is the far side, in metres
        person = picture.read()[picture.read_hidden() > 0]
        assert len(person) == pytest.approx(300 * 120, rel=0.2) and np.abs(person.mean(axis=0) - (20, 20, 200)).max() < 25
        (cut_out,) = court_shots.load_people(out)
        assert cv2.imread(str(cut_out), cv2.IMREAD_UNCHANGED).shape[2] == 4

    def test_who_the_dataset_does_not_mark_is_found(self, tmp_path: Path) -> None:
        """421 of its 728 pictures: a floor painted over the players taught that lines go over them."""
        source, out = tmp_path / "ds", tmp_path / "out"
        _write_view(source, "KS-FR-BLOIS", "camcourt1_1")
        court_pictures.main(["deepsport", str(source), str(out)], find_people=_reddish)
        assert court_shots.load_shots(out)[0].pictures[0].read_hidden().any()

    def test_it_goes_on_where_it_was_left(self, tmp_path: Path) -> None:
        """Ten minutes of the GPU: a run cut short does not begin again."""
        source, out, asked = tmp_path / "ds", tmp_path / "out", []

        def find(picture: np.ndarray) -> np.ndarray:
            asked.append(picture.shape)
            return _reddish(picture)

        for stem in ("camcourt1_1", "camcourt1_2"):
            _write_view(source, "KS-FR-BLOIS", stem)
            assert court_pictures.main(["deepsport", str(source), str(out)], find_people=find) == 0
        assert len(asked) == 2 and len(court_shots.load_shots(out)) == 2

    def test_both_cameras_of_an_instant_make_one_shot(self, tmp_path: Path) -> None:
        source, out = tmp_path / "ds", tmp_path / "out"
        for stem in ("camcourt1_1", "camcourt2_1", "camcourt1_2"):
            _write_view(source, "KS-FR-BLOIS", stem)
        court_pictures.main(["deepsport", str(source), str(out)], find_people=_reddish)
        assert sorted(len(shot.pictures) for shot in court_shots.load_shots(out)) == [1, 2]

    def test_world_y_runs_toward_the_camera_regression(self) -> None:
        """DeepSportRadar measures y toward the camera (cm); ours has y = 15 on the far side.
        Without y_ds = 15 - y the keypoint experiments A-C were off by a constant 6-10 m."""
        assert (deepsport.COURT_TO_WORLD_PLANE @ [0.0, 0.0, 1.0]).tolist() == [0.0, 1500.0, 1.0]
        assert (deepsport.COURT_TO_WORLD_PLANE @ [28.0, 15.0, 1.0]).tolist() == [2800.0, 0.0, 1.0]

    def test_skips_views_without_picture(self, tmp_path: Path) -> None:
        _write_view(tmp_path, "KS-FR-BLOIS", "a")
        (tmp_path / "KS-FR-BLOIS" / "24330" / "a_0.png").unlink()
        assert list(deepsport.iter_views(tmp_path)) == []


def _landmarks_in(view: CameraViews) -> dict[str, tuple[float, float]]:
    """What a person would mark in that frame."""
    pixels = project(view, np.array([[mark.x_m, mark.y_m, 0.0] for mark in COURT_LANDMARKS]))[0][0] - 0.5
    inside = {mark.id: (float(u), float(v)) for mark, (u, v) in zip(COURT_LANDMARKS, pixels, strict=True)}
    return {k: (u, v) for k, (u, v) in inside.items() if 0 <= u < SIZE[0] and 0 <= v < SIZE[1]}


@pytest.fixture
def bench(tmp_path: Path) -> tuple[Path, CameraViews]:
    """A bench with a clip of a camera that has a lens, and the court marked in three of its frames."""
    truth = panning_camera(40)
    clip = tmp_path / "clips" / "hall-a-1.mp4"
    clip.parent.mkdir()
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"mp4v"), 1.0, SIZE)
    for grey in pictures_of(truth, 1):
        writer.write(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
    writer.release()
    entry = register_clip(clip, clips_dir=clip.parent, clip_id="hall-a-1", game_id="hall-a", kind=ClipKind.BROADCAST,
                          source="synthetic", rights="own")
    save_manifest(BenchManifest(clips=[entry]), tmp_path / "manifest.json")
    marked = {number: _landmarks_in(truth.take([number - 1])) for number in (3, 15, 27)}
    save_annotation(ClipAnnotation(clip_id="hall-a-1", keypoints=marked), tmp_path / "annotations" / "hall-a-1")
    return tmp_path, truth


class _TrueLines:
    """In place of the line model: it knows by heart the clip of the bench."""

    def __init__(self, truth: CameraViews, court: CourtSize = OFFICIAL_COURT) -> None:
        self._truth, self._pictures = replace(truth, court=court), np.stack(pictures_of(truth, 1)).astype(int)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        which = int(np.abs(self._pictures - bgr[..., 0]).mean(axis=(1, 2)).argmin())
        return line_labels(self._truth.take([which]))[0]


def _no_lines(bgr: np.ndarray) -> np.ndarray:
    return np.zeros(bgr.shape[:2], np.uint8)


class TestBench:
    @staticmethod
    def _run(folder: Path, out: Path, *more: str, see_lines: Callable[[np.ndarray], np.ndarray] = _no_lines) -> int:
        args = ["bench", str(out), "--bench-dir", str(folder), "--manifest", str(folder / "manifest.json"), *more]
        return court_pictures.main(args, find_people=_reddish, see_lines=see_lines)

    @pytest.mark.parametrize("marked", [True, False], ids=["marcado por una persona", "encontrado solo"])
    def test_a_hall_gives_pictures_of_every_way_the_camera_looked(
        self, bench: tuple[Path, CameraViews], tmp_path: Path, marked: bool
    ) -> None:
        """Without marks, with the camera that the analysis finds from the lines that the model already sees."""
        folder, truth = bench
        out = tmp_path / "out"
        if not marked:
            shutil.rmtree(folder / "annotations")
        assert self._run(folder, out, "--pictures", "6", see_lines=_no_lines if marked else _TrueLines(truth)) == 0
        shots = court_shots.load_shots(out)
        assert len(shots) == 6 and {shot.hall for shot in shots} == {"hall-a"}  # the same in every clip of the match
        errors = []
        for shot in shots:
            clip, number = shot.pictures[0].image.stem.rsplit("_", 1)
            assert clip == "hall-a-1"
            number = int(number) - 1
            for mark, (u, v) in _landmarks_in(truth.take([number])).items():
                seen = shot.pictures[0].to_image @ [LANDMARKS_BY_ID[mark].x_m, LANDMARKS_BY_ID[mark].y_m, 1.0]
                errors.append(np.hypot(*(seen[:2] / seen[2] - (u, v))))
        assert len(errors) > 20 and np.mean(errors) < 1.5  # px

    def test_a_picture_loses_its_lens(self) -> None:
        """The homography of the picture is exact: the lens is taken out of the picture instead."""
        view = panning_camera(1, lens=0.15)
        picture, corner = np.zeros((SIZE[1], SIZE[0], 3), np.uint8), np.array([[10.0, 4.0, 0.0]])
        u, v = np.round(project(view, corner)[0][0, 0] - 0.5).astype(int)
        cv2.circle(picture, (int(u), int(v)), 4, (255, 255, 255), -1)
        straight, hidden, to_image = court_pictures.without_lens(picture, np.zeros(picture.shape[:2], np.uint8), view)
        row, column = (axis.mean() for axis in np.nonzero(straight[..., 0] > 128))
        seen = to_image @ [10.0, 4.0, 1.0]
        assert (column, row) == pytest.approx(seen[:2] / seen[2], abs=0.8) and np.hypot(u - column, v - row) > 1.5
        assert hidden[0, 0] == 255 or not hidden.any()

    @pytest.mark.parametrize(("annotated", "lines", "sure"), [
        (False, "none", "0.7"),  # no court is found
        (True, "none", "0.7"),  # its people are annotated, but not its court
        (False, "true", "0.999"),  # it is, not as well as asked
        (False, "no weights", "0.7"),  # whoever starts from nothing has no line model yet
    ])
    def test_nothing_is_learnt_from_a_court_that_is_not_known_for_sure(
        self, bench: tuple[Path, CameraViews], tmp_path: Path, capsys: pytest.CaptureFixture[str],
        annotated: bool, lines: str, sure: str,
    ) -> None:
        folder, truth = bench
        shutil.rmtree(folder / "annotations")
        if annotated:
            save_annotation(ClipAnnotation(clip_id="hall-a-1"), folder / "annotations" / "hall-a-1")
        no_weights = CourtLineModel(tmp_path / "none.pt", CourtModelsConfig(), "cpu").labels
        see_lines = {"none": _no_lines, "true": _TrueLines(truth), "no weights": no_weights}[lines]
        assert self._run(folder, tmp_path / "out", "--sure", sure, see_lines=see_lines) == 0
        said = capsys.readouterr().out
        assert "OMITIDO hall-a-1" in said and "anota" in said and not (tmp_path / "out").exists()

    def test_a_court_of_another_size_teaches_nothing(self, bench: tuple[Path, CameraViews], tmp_path: Path,
                                                     capsys: pytest.CaptureFixture[str]) -> None:
        """#191: once measured it is found beyond doubt, but the pictures are labelled with the lines of an official one."""
        folder, truth = bench
        shutil.rmtree(folder / "annotations")
        small = _TrueLines(truth, CourtSize(27.0, 14.4))
        assert self._run(folder, tmp_path / "out", see_lines=small) == 0
        said = capsys.readouterr().out
        assert "OMITIDO hall-a-1" in said and "no mide 28 × 15 m" in said and "anota" not in said and not (tmp_path / "out").exists()

    def test_making_them_again_leaves_none_of_the_previous_ones_regression(
        self, bench: tuple[Path, CameraViews], tmp_path: Path
    ) -> None:
        """The pictures picked only the first time stayed with the camera of then: after correcting a
        mark, the model went on learning from the wrong one."""
        folder, _ = bench
        out, another = tmp_path / "out", (np.zeros((9, 9, 3), np.uint8), np.zeros((9, 9), np.uint8), np.eye(3))
        court_shots.save_picture(out, "hall-a", "hall-a-10_00001", *another)  # of another clip of the hall
        for count in (6, 3):
            assert self._run(folder, out, "--pictures", str(count)) == 0
            assert len(court_shots.load_shots(out)) == count + 1
        shutil.rmtree(folder / "annotations")  # and now its court is not known
        assert self._run(folder, out) == 0
        assert [path.name for path in sorted((out / "hall-a").iterdir())] == [
            "hall-a-10_00001.hidden.png", "hall-a-10_00001.jpg", "hall-a-10_00001.json"]

    def test_without_the_weights_the_previous_ones_stay(self, bench: tuple[Path, CameraViews], tmp_path: Path) -> None:
        """That they are missing says nothing against the camera that was found."""
        folder, truth = bench
        out = tmp_path / "out"
        shutil.rmtree(folder / "annotations")
        assert self._run(folder, out, "--pictures", "3", see_lines=_TrueLines(truth)) == 0
        no_weights = CourtLineModel(tmp_path / "none.pt", CourtModelsConfig(), "cpu").labels
        assert self._run(folder, out, see_lines=no_weights) == 0
        assert len(court_shots.load_shots(out)) == 3

    def test_a_frame_that_cannot_be_read_is_left_out_regression(
        self, bench: tuple[Path, CameraViews], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A container that announces more frames than it holds stopped the whole bench with a ValueError."""
        folder, _ = bench
        numbers = court_pictures.keyframe_numbers
        monkeypatch.setattr(court_pictures, "keyframe_numbers", lambda *args: [*numbers(*args), 4000])
        assert self._run(folder, tmp_path / "out", "--pictures", "6") == 0
        assert len(court_shots.load_shots(tmp_path / "out")) == 6

    @pytest.mark.parametrize("marked", [True, False])
    def test_a_clip_that_cannot_be_read_does_not_stop_the_others_regression(
        self, bench: tuple[Path, CameraViews], tmp_path: Path, capsys: pytest.CaptureFixture[str], marked: bool
    ) -> None:
        folder, _ = bench
        manifest = load_manifest(folder / "manifest.json")
        lost = manifest.clips[0].model_copy(update={"id": "lost-1", "file": "lost-1.mp4"})
        save_manifest(BenchManifest(clips=[lost, *manifest.clips]), folder / "manifest.json")
        if marked:
            shutil.copytree(folder / "annotations" / "hall-a-1", folder / "annotations" / "lost-1")
        assert self._run(folder, tmp_path / "out", "--pictures", "6") == 1
        assert "FALLO lost-1" in capsys.readouterr().out and len(court_shots.load_shots(tmp_path / "out")) == 6
