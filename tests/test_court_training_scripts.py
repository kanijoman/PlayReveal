"""Court model data and training scripts (#174): DeepSportRadar reading, synthetic camera poses,
the dataset writer and the pure parts of both trainings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import court_synthetic  # noqa: E402
import deepsport  # noqa: E402
import deepsport_court_dataset  # noqa: E402
import train_court_keypoints  # noqa: E402
import train_court_lines  # noqa: E402

from playreveal.court.court_lines import LINE_CLASSES  # noqa: E402
from playreveal.court.landmarks import COURT_LANDMARKS, LANDMARKS_BY_ID  # noqa: E402

# A real DeepSportRadar calibration (Blois, view 1), lens distortion left out.
_CALIBRATION = {
    "view_index": 1,
    "KK": [1863.12793, 0.0, 811.5, 0.0, 1863.12793, 616.5, 0.0, 0.0, 1.0],
    "R": [0.919742, -0.39219, 0.016209, 0.161262, 0.415188, 0.895329, -0.357869, -0.820857, 0.445111],
    "T": [-212.795746, -392.765686, 3203.063721],
    "kc": [0.0, 0.0, 0.0, 0.0, 0.0],
    "img_width": 1624,
    "img_height": 1234,
}


def _write_view(root: Path, arena: str, stem: str) -> None:
    folder = root / arena / "24330"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps({"calibration": _CALIBRATION}), encoding="utf-8")
    cv2.imwrite(str(folder / f"{stem}_0.png"), np.full((1234, 1624, 3), 90, np.uint8))


@pytest.fixture
def view(tmp_path: Path) -> deepsport.DeepSportView:
    _write_view(tmp_path, "KS-FR-BLOIS", "camcourt1_1")
    return next(deepsport.iter_views(tmp_path))


class TestDeepSport:
    def test_world_y_runs_toward_the_camera_regression(self) -> None:
        """DeepSportRadar measures y toward the camera (cm); ours has y = 15 on the far side.
        Without y_ds = 15 - y the keypoint experiments A-C were off by a constant 6-10 m."""
        world = deepsport.to_world(np.array([[0.0, 0.0], [28.0, 15.0]]))
        assert world.tolist() == [[0.0, 1500.0, 0.0], [2800.0, 0.0, 0.0]]

    def test_near_sideline_is_lower_in_the_picture(self, view: deepsport.DeepSportView) -> None:
        project = deepsport.projector(view, scale=1.0)
        near, _ = project(np.array([[14.0, 0.0]]))
        far, _ = project(np.array([[14.0, 15.0]]))
        assert near[0, 1] > far[0, 1]

    def test_reads_calibration_and_image(self, view: deepsport.DeepSportView) -> None:
        assert view.arena == "KS-FR-BLOIS"
        assert view.stem == "camcourt1_1_v1"
        assert view.image_path.name == "camcourt1_1_0.png"
        assert view.K[0, 0] == pytest.approx(1863.12793)

    def test_skips_views_without_image(self, tmp_path: Path) -> None:
        _write_view(tmp_path, "KS-FR-BLOIS", "a")
        (tmp_path / "KS-FR-BLOIS" / "24330" / "a_0.png").unlink()
        assert list(deepsport.iter_views(tmp_path)) == []

    def test_scaled_projection(self, view: deepsport.DeepSportView) -> None:
        full, _ = deepsport.projector(view, scale=1.0)(np.array([[14.0, 7.5]]))
        half, _ = deepsport.projector(view, scale=0.5)(np.array([[14.0, 7.5]]))
        assert half == pytest.approx(full * 0.5)


class TestSyntheticView:
    def test_labels_follow_the_warp(self, view: deepsport.DeepSportView) -> None:
        rng = np.random.default_rng(0)
        synthetic = court_synthetic.random_view(view, rng, out_size=(480, 256))
        assert synthetic is not None
        source = deepsport.plane_homography(view) @ deepsport.COURT_TO_WORLD_PLANE
        for lm in COURT_LANDMARKS[:6]:
            p = np.array([lm.x_m, lm.y_m, 1.0])
            via_warp = synthetic.warp @ source @ p
            direct = synthetic.court_to_image @ p
            assert via_warp[:2] / via_warp[2] == pytest.approx(direct[:2] / direct[2], abs=1e-6)

    def test_virtual_camera_is_above_the_floor_and_sees_the_court(self, view: deepsport.DeepSportView) -> None:
        rng = np.random.default_rng(1)
        for _ in range(5):
            synthetic = court_synthetic.random_view(view, rng, out_size=(480, 256))
            assert synthetic is not None
            assert synthetic.camera_height_cm >= court_synthetic.MIN_HEIGHT_CM
            assert synthetic.visible_landmarks >= court_synthetic.MIN_VISIBLE_LANDMARKS


class TestKeypointLabel:
    def test_yolo_pose_line(self) -> None:
        px = np.zeros((len(COURT_LANDMARKS), 2))
        visible = np.zeros(len(COURT_LANDMARKS), bool)
        px[0], px[1] = (100, 50), (300, 150)
        visible[:2] = True
        fields = deepsport_court_dataset.keypoint_label(px, visible, (400, 200)).split()
        assert fields[0] == "0"
        box = [float(v) for v in fields[1:5]]
        assert all(0 <= v <= 1 for v in box)
        assert fields[5:8] == ["0.250000", "0.250000", "2"]
        assert fields[11:14] == ["0", "0", "0"]
        assert len(fields) == 5 + 3 * len(COURT_LANDMARKS)


class TestDatasetWriter:
    def test_splits_by_arena_with_synthetic_views_for_training(self, tmp_path: Path) -> None:
        source, out = tmp_path / "ds", tmp_path / "out"
        _write_view(source, "KS-FR-BLOIS", "a")
        _write_view(source, "KS-FR-NANTES", "b")
        deepsport_court_dataset.main([str(source), str(out), "--synthetic", "2", "--held-out", "KS-FR-NANTES",
                                      "--width", "480"])
        train = sorted(p.name for p in (out / "train" / "KS-FR-BLOIS" / "images").iterdir())
        assert train == ["a_v1_orig.jpg", "a_v1_s0.jpg", "a_v1_s1.jpg"]
        assert sorted(p.name for p in (out / "test" / "KS-FR-NANTES" / "images").iterdir()) == ["b_v1_orig.jpg"]
        mask = cv2.imread(str(out / "train" / "KS-FR-BLOIS" / "masks" / "a_v1_orig.png"), 0)
        assert set(np.unique(mask)) - {0} <= set(range(1, len(LINE_CLASSES)))
        assert (mask > 0).sum() > 100
        label = (out / "train" / "KS-FR-BLOIS" / "labels" / "a_v1_s0.txt").read_text(encoding="utf-8")
        assert len(label.split()) == 5 + 3 * len(COURT_LANDMARKS)
        truth = json.loads((out / "test" / "landmarks.json").read_text(encoding="utf-8"))
        assert set(truth) == {"KS-FR-NANTES/b_v1_orig"}

    def test_refuses_an_output_with_an_earlier_split_regression(self, tmp_path: Path) -> None:
        """Writing over an earlier output kept its training pictures: an arena held out now could still
        be in `train` from the run before, and both trainers would learn from the test arena."""
        source, out = tmp_path / "ds", tmp_path / "out"
        _write_view(source, "KS-FR-BLOIS", "a")
        _write_view(source, "KS-FR-NANTES", "b")
        args = [str(source), str(out), "--synthetic", "0", "--width", "480"]
        assert deepsport_court_dataset.main([*args, "--held-out", "KS-FR-BLOIS"]) == 0
        assert deepsport_court_dataset.main([*args, "--held-out", "KS-FR-NANTES"]) == 1
        assert not (out / "test" / "KS-FR-NANTES").exists()


class TestKeypointTraining:
    def test_flip_index_mirrors_the_length(self) -> None:
        flip = train_court_keypoints.flip_index()
        ids = [lm.id for lm in COURT_LANDMARKS]
        assert ids[flip[ids.index("c_bl")]] == "c_br"
        assert ids[flip[ids.index("m_c")]] == "m_c"
        assert [flip[i] for i in flip] == list(range(len(ids)))
        for i, j in enumerate(flip):
            a, b = LANDMARKS_BY_ID[ids[i]], LANDMARKS_BY_ID[ids[j]]
            assert (a.x_m, a.y_m) == pytest.approx((28 - b.x_m, b.y_m))

    def test_dataset_yaml(self, tmp_path: Path) -> None:
        yaml_path = train_court_keypoints.write_dataset_yaml(tmp_path, ["a.jpg", "b.jpg"], tmp_path / "val")
        text = yaml_path.read_text(encoding="utf-8")
        assert "kpt_shape:" in text and "flip_idx:" in text
        assert (tmp_path / "train.txt").read_text(encoding="utf-8").splitlines() == [
            str(Path(name).resolve()) for name in ("a.jpg", "b.jpg")]

    def test_dataset_paths_are_absolute_regression(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Ultralytics joins relative dataset paths to the folder of the YAML: with the documented
        relative command the validation folder was looked up under the runs folder and training aborted."""
        import yaml

        monkeypatch.chdir(tmp_path)
        (tmp_path / "runs").mkdir()
        (tmp_path / "val").mkdir()
        spec = yaml.safe_load(train_court_keypoints.write_dataset_yaml(Path("runs"), ["a.jpg"], Path("val"))
                              .read_text(encoding="utf-8"))
        assert Path(spec["train"]) == (tmp_path / "runs" / "train.txt").resolve()
        assert Path(spec["val"]) == (tmp_path / "val").resolve()
        assert Path((tmp_path / "runs" / "train.txt").read_text(encoding="utf-8").strip()).is_absolute()


class TestLineTraining:
    def test_augmented_crop_keeps_labels(self) -> None:
        image = np.full((300, 500, 3), 120, np.uint8)
        mask = np.zeros((300, 500), np.uint8)
        mask[150, :] = 3
        rng = np.random.default_rng(0)
        aug_image, aug_mask = train_court_lines.augment(image, mask, rng, crop=(128, 256))
        assert aug_image.shape == (128, 256, 3)
        assert aug_mask.shape == (128, 256)
        assert set(np.unique(aug_mask)) <= {0, 3}

    def test_pairs_of_finds_images_and_masks(self, tmp_path: Path) -> None:
        arena = tmp_path / "train" / "KS-FR-BLOIS"
        (arena / "images").mkdir(parents=True)
        (arena / "masks").mkdir()
        (arena / "images" / "a.jpg").write_bytes(b"")
        (arena / "masks" / "a.png").write_bytes(b"")
        (arena / "images" / "orphan.jpg").write_bytes(b"")
        pairs = train_court_lines.pairs_of([arena])
        assert [(i.name, m.name) for i, m in pairs] == [("a.jpg", "a.png")]

    def test_dataset_can_go_to_loader_workers_regression(self, tmp_path: Path) -> None:
        """Windows starts DataLoader workers by pickling the dataset: a class defined inside a function
        failed with "Can't pickle local object" before the first batch."""
        import pickle

        image, mask = tmp_path / "a.jpg", tmp_path / "a.png"
        cv2.imwrite(str(image), np.full((64, 96, 3), 120, np.uint8))
        cv2.imwrite(str(mask), np.zeros((64, 96), np.uint8))
        dataset = pickle.loads(pickle.dumps(train_court_lines.LineSet([(image, mask)], False, 0)))
        x, y = dataset[0]
        assert len(dataset) == 1 and tuple(x.shape) == (3, 64, 96) and tuple(y.shape) == (64, 96)
