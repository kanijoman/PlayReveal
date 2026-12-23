"""Court model data and training scripts (#174): DeepSportRadar reading, synthetic camera poses,
the dataset writer and the pure parts of the training."""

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
import train_court_lines  # noqa: E402

from playreveal.court.court_lines import LINE_CLASSES  # noqa: E402
from playreveal.court.landmarks import COURT_LANDMARKS  # noqa: E402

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


class TestLineTraining:
    @pytest.mark.parametrize("split", ["train", "test"])
    def test_data_without_one_of_the_splits_is_reported_regression(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], split: str
    ) -> None:
        """Review of #192: with no arena held out there is no `test` folder, and it died listing it."""
        (tmp_path / split).mkdir()
        assert train_court_lines.main([str(tmp_path)]) == 1
        assert "no held-out arena" in capsys.readouterr().out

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
