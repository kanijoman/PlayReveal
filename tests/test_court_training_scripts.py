"""Training of the court line model (#174, #188): how well it does in a hall it has never seen
(scripts/court_lines_measure.py) and the training itself (scripts/train_court_lines.py)."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import court_floor  # noqa: E402
import court_lines_measure  # noqa: E402
import court_samples  # noqa: E402
import court_scene  # noqa: E402
import court_shots  # noqa: E402
import train_court_lines  # noqa: E402

_SIZE = (960, 540)
_TO_IMAGE = court_scene.aimed_camera(np.array([14.0, -9.0, 5.0]), np.array([20.0, 7.0, 0.0]), 700.0, _SIZE).floor()
_TRUTH = court_floor.line_labels(_TO_IMAGE, _SIZE[::-1])
_NOBODY = np.zeros(_SIZE[::-1], np.uint8)


class TestMeasure:
    def test_the_true_lines_get_it_all(self) -> None:
        score = court_lines_measure.compare(_TRUTH, _TO_IMAGE, _NOBODY)
        assert score.found > 0.97 and score.right > 0.99

    @pytest.mark.parametrize(("name", "labels"), [
        ("nothing", np.zeros_like(_TRUTH)), ("lines out of place", np.roll(_TRUTH, (25, 25), axis=(0, 1))),
        ("another line of the court", np.where(_TRUTH > 0, _TRUTH % 7 + 1, 0)),
    ])
    def test_what_is_not_there_counts_for_nothing(self, name: str, labels: np.ndarray) -> None:
        score = court_lines_measure.compare(labels.astype(np.uint8), _TO_IMAGE, _NOBODY)
        assert score.found < 0.12 and score.right < 0.2

    def test_missing_a_line_and_making_one_up_are_told_apart(self) -> None:
        few = np.where(_TRUTH == 7, 7, 0).astype(np.uint8)
        many = _TRUTH.copy()
        many[60:64] = 3  # across the stands
        missed, invented = (court_lines_measure.compare(labels, _TO_IMAGE, _NOBODY) for labels in (few, many))
        assert missed.found < 0.6 and missed.right > 0.99 and invented.found > 0.97 and invented.right < 0.95

    def test_nothing_is_asked_about_what_is_hidden(self) -> None:
        hidden, labels = _NOBODY.copy(), _TRUTH.copy()
        hidden[:, 400:700] = 255
        labels[:, 400:700] = 0
        assert court_lines_measure.compare(labels, _TO_IMAGE, hidden).found > 0.97
        labels[:, 400:700] = 5
        assert court_lines_measure.compare(labels, _TO_IMAGE, hidden).right > 0.97

    def test_a_hall_is_all_its_pictures_together(self) -> None:
        total = court_lines_measure.Score(9, 10, 1, 2) + court_lines_measure.Score(1, 90, 3, 6)
        assert total.found == pytest.approx(0.1) and total.right == pytest.approx(0.5)
        assert court_lines_measure.Score(0, 0, 0, 0).found == 0.0


@pytest.fixture
def folders(tmp_path: Path) -> list[Path]:
    """Two sources: one of a single hall, the other of two."""
    picture = np.full((*_SIZE[::-1], 3), 90, np.uint8)
    picture[_TRUTH > 0] = 250
    for source, hall in (("one", "hall-a"), ("two", "hall-b"), ("two", "hall-c")):
        for name in ("1", "2"):
            court_shots.save_picture(tmp_path / source, hall, name, picture, _NOBODY, _TO_IMAGE)
    return [tmp_path / "one", tmp_path / "two"]


class TestSavePicture:
    def test_a_description_cut_short_does_not_pass_for_a_whole_picture_regression(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A disk that filled up while the json was written left it cut short: `has_picture` took the picture
        for a whole one, so it was not made again, and `load_shots` failed to read it."""
        whole_open = Path.open

        def open_on_a_full_disk(path: Path, mode: str = "r", *args: object, **kwargs: object) -> object:
            handle = whole_open(path, mode, *args, **kwargs)  # type: ignore[call-overload]
            if "w" in mode and ".json" in path.name:
                handle.write("{")
                handle.close()
                raise OSError("No space left on device")
            return handle

        picture = np.zeros((*_SIZE[::-1], 3), np.uint8)
        with monkeypatch.context() as full_disk:
            full_disk.setattr(Path, "open", open_on_a_full_disk)
            with pytest.raises(OSError, match="No space left"):
                court_shots.save_picture(tmp_path, "hall-a", "1", picture, _NOBODY, _TO_IMAGE)
        assert not court_shots.has_picture(tmp_path, "hall-a", "1") and court_shots.load_shots(tmp_path) == []
        court_shots.save_picture(tmp_path, "hall-a", "1", picture, _NOBODY, _TO_IMAGE)
        assert len(court_shots.load_shots(tmp_path)) == 1


def _tiny_network(encoder: str, pretrained: bool = False) -> object:
    import torch

    return torch.nn.Conv2d(3, 8, 1)


class TestSamples:
    def test_every_source_counts_alike_and_no_hall_held_out_takes_part(self, folders: list[Path], monkeypatch: pytest.MonkeyPatch) -> None:
        asked: list[str] = []

        def make(maker: object, shot: court_shots.Shot, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            asked.append(shot.hall)
            return np.zeros((32, 32, 3), np.uint8), np.zeros((32, 32), np.uint8)

        monkeypatch.setattr(court_samples.Maker, "make", make)
        samples = train_court_lines.Samples(folders, ["hall-c"], seed=0, count=400)
        for i in range(len(samples)):
            samples[i]
        assert asked.count("hall-a") == pytest.approx(200, abs=40) and asked.count("hall-b") + asked.count("hall-a") == 400

    def test_the_people_of_a_hall_held_out_do_not_stand_on_the_others_regression(self, folders: list[Path]) -> None:
        """They were cut out with the edge of its floor around them, so the model saw something of the hall
        that was to say how it does in one it has never seen."""
        people = folders[1] / court_shots.PEOPLE
        people.mkdir()
        for name in ("hall-b_1_1001.png", "hall-c_1_1001.png", "hall-c_2_1002.png", "hall-cb_1_1001.png"):
            (people / name).write_bytes(b"")
        samples = train_court_lines.Samples(folders, ["hall-c"], seed=0, count=1)
        assert [path.name for path in samples.maker.people] == ["hall-b_1_1001.png", "hall-cb_1_1001.png"]

    def test_they_can_go_to_the_loader_workers_and_are_the_same_there_regression(self, folders: list[Path]) -> None:
        """Windows starts DataLoader workers by pickling the dataset: a class defined inside a function
        failed with "Can't pickle local object" before the first batch."""
        samples = train_court_lines.Samples(folders, [], seed=3, count=10)
        copy = pickle.loads(pickle.dumps(samples))
        (x, y), (again, same) = samples[7], copy[7]
        assert tuple(x.shape) == (3, *court_samples.CROP) and tuple(y.shape) == court_samples.CROP
        assert bool((x == again).all()) and bool((y == same).all())


class TestTraining:
    def _run(self, folders: list[Path], tmp_path: Path, *more: str) -> int:
        return train_court_lines.main([*map(str, folders), "--steps", "3", "--batch", "2", "--workers", "0", "--every", "2", "--device", "cpu",
                                       "--runs", str(tmp_path / "runs"), "--name", "try", *more])

    def test_it_leaves_the_weights_and_says_how_it_does_in_the_halls_held_out(
        self, folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import torch

        monkeypatch.setattr(train_court_lines, "build_line_network", _tiny_network)
        assert self._run(folders, tmp_path, "--hold-out", "hall-c") == 0
        weights = torch.load(tmp_path / "runs" / "try" / "last.pt", weights_only=True)
        assert set(weights) == {"weight", "bias"}
        out = capsys.readouterr().out
        assert "2 pabellones" in out and out.count("hall-c") == 2 + 1  # what is held out, and two measures

    def test_it_can_go_on_from_other_weights(self, folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import torch

        monkeypatch.setattr(train_court_lines, "build_line_network", _tiny_network)
        first = _tiny_network("")
        torch.save(first.state_dict(), tmp_path / "first.pt")  # type: ignore[attr-defined]
        assert self._run(folders, tmp_path, "--init", str(tmp_path / "first.pt"), "--lr", "1e-9") == 0
        after = torch.load(tmp_path / "runs" / "try" / "last.pt", weights_only=True)
        assert torch.allclose(after["weight"], first.weight.detach(), atol=1e-5)  # type: ignore[attr-defined]

    def test_without_a_gpu_it_uses_the_cpu_regression(
        self, folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The device was always cuda unless said otherwise: it failed after loading every picture."""
        import torch

        used: list[str] = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(train_court_lines, "_train", lambda samples, held_out, args: used.append(args.device) or tmp_path)
        assert train_court_lines.main([*map(str, folders), "--steps", "1"]) == 0
        assert used == ["cpu"]

    @pytest.mark.parametrize(("device", "mixed"), [("cuda", True), ("cuda:1", True), ("cpu", False), ("mps", False)])
    def test_a_gpu_with_a_number_trains_as_fast_regression(self, device: str, mixed: bool) -> None:
        """cuda:0 trained in full precision without a word."""
        assert train_court_lines._mixed_precision(device) is mixed

    def test_a_folder_without_pictures_stops_it_before_it_starts_regression(
        self, folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A mistyped folder was left out without a word, and --install put weights that had learnt nothing from it."""
        monkeypatch.setattr(train_court_lines, "build_line_network", _tiny_network)
        assert self._run([*folders, tmp_path / "bnch"], tmp_path) == 1
        assert "bnch" in capsys.readouterr().out and not (tmp_path / "runs").exists()

    @pytest.mark.parametrize(("more", "message"), [
        (("--hold-out", "hall-x"), "hall-x"), (("--hold-out", "hall-a", "hall-b", "hall-c"), "no queda ningún pabellón"),
    ])
    def test_a_mistaken_hall_stops_it_before_it_starts(
        self, folders: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str], more: tuple[str, ...], message: str
    ) -> None:
        """A name that is not there would train with the hall that was to be left out."""
        assert self._run(folders, tmp_path, *more) == 1
        assert message in capsys.readouterr().out and not (tmp_path / "runs").exists()
