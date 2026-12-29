"""The scripts of how people look (#22): the network is fetched on purpose, and the people of the bench teach how to read it."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fetch_looks_weights  # noqa: E402
import learn_looks  # noqa: E402

from playreveal.evaluation.bench import BenchManifest, ClipKind, register_clip, save_manifest  # noqa: E402
from playreveal.identification.looks import WEIGHTS_FILE, LookModel, learnt_from_file  # noqa: E402

_SHIRTS = {"home": (30, 30, 200), "away": (200, 60, 20), "referee": (40, 200, 240), "other": (90, 90, 90)}  # BGR
_FRAMES, _WIDTH, _HEIGHT = 6, 480, 160


class TestFetching:
    @staticmethod
    def _transformers(writes: bool) -> tuple[SimpleNamespace, MagicMock]:
        """What the library does: `save_pretrained` leaves the weights in the folder that it is told."""
        def save(folder: Path) -> None:
            if writes:
                (Path(folder) / WEIGHTS_FILE).write_bytes(b"w")

        network = MagicMock()
        network.save_pretrained.side_effect = save
        fetched = MagicMock(return_value=network)
        return SimpleNamespace(SiglipVisionModel=SimpleNamespace(from_pretrained=fetched)), fetched

    def test_only_the_half_that_sees_is_kept_and_always_of_the_same_version(self, tmp_path: Path) -> None:
        library, fetched = self._transformers(writes=True)
        with patch.dict(sys.modules, {"transformers": library}):
            assert fetch_looks_weights.main(["--folder", str(tmp_path / "looks")]) == 0
        assert (tmp_path / "looks" / WEIGHTS_FILE).is_file() and len(fetched.call_args.kwargs["revision"]) == 40

    def test_what_is_there_is_not_fetched_again(self, tmp_path: Path) -> None:
        (tmp_path / WEIGHTS_FILE).write_bytes(b"w")
        library, fetched = self._transformers(writes=True)
        with patch.dict(sys.modules, {"transformers": library}):
            assert fetch_looks_weights.main(["--folder", str(tmp_path)]) == 0
        fetched.assert_not_called()

    def test_if_it_cannot_be_fetched_it_says_so(self, tmp_path: Path) -> None:
        library, _ = self._transformers(writes=False)
        with patch.dict(sys.modules, {"transformers": library}):
            assert fetch_looks_weights.main(["--folder", str(tmp_path)]) == 1


def _sees(pictures: np.ndarray) -> np.ndarray:
    """In place of the network: what it sees of someone is the colour of their shirt."""
    shirt = pictures[:, 80:110, 100:156].reshape(len(pictures), -1, 3).mean(1) / 255
    return np.hstack([shirt, np.zeros((len(shirt), 13))])


@pytest.fixture()
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three matches of a clip each, with twelve people in every frame, and in place of the network, `_sees`."""
    clips, people, entries = tmp_path / "clips", {}, []
    clips.mkdir()
    rng = np.random.default_rng(0)
    for number in range(3):
        path = clips / f"g{number}-1.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (_WIDTH, _HEIGHT))
        for _ in range(_FRAMES):
            frame = rng.integers(110, 150, (_HEIGHT, _WIDTH, 3), np.uint8)
            for place, who in enumerate(list(_SHIRTS) * 3):
                frame[20:140, 40 * place + 4:40 * place + 36] = _SHIRTS[who]
            writer.write(frame)
        writer.release()
        people[path.stem] = [[frame, 40 * place + 4, 20, 40 * place + 36, 140, who]
                             for frame in (1, 3, _FRAMES) for place, who in enumerate(list(_SHIRTS) * 3)]
        entries.append(register_clip(path, clips_dir=clips, clip_id=path.stem, game_id=f"g{number}", kind=ClipKind.BROADCAST,
                                     source="s", rights="r"))
    save_manifest(BenchManifest(clips=entries), tmp_path / "manifest.json")
    (tmp_path / "people.json").write_text(json.dumps({"schema_version": 1, "clips": people}), encoding="utf-8")
    monkeypatch.setattr(LookModel, "_load", lambda _self: _sees)
    monkeypatch.setattr(learn_looks, "PICTURE_AXES", 3)
    monkeypatch.setattr(learn_looks, "COLOUR_AXES", 3)
    return tmp_path


def _run(bench: Path, *more: str) -> int:
    return learn_looks.main(["--bench-dir", str(bench), "--manifest", str(bench / "manifest.json"),
                             "--people", str(bench / "people.json"), "--device", "cpu", *more])


class TestLearning:
    def test_what_is_learnt_tells_a_player_a_referee_and_the_rest(self, bench: Path) -> None:
        assert _run(bench, "--out", str(bench / "looks.npz")) == 0
        learnt = learnt_from_file(bench / "looks.npz")
        shirts = np.array([[*colour[::-1], *[0] * 13] for colour in _SHIRTS.values()], float)
        shirts[:, :3] /= 255
        assert learnt.roles(shirts).argmax(1).tolist() == [0, 0, 1, 2]
        home, away, *_ = learnt.style(shirts, np.zeros((4, 360)))
        assert learnt.picture_axes.shape == (16, 3) and np.linalg.norm(home - away) > 0.5

    def test_it_says_how_well_it_goes_with_the_matches_that_did_not_teach(
        self, bench: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _run(bench, "--check", "--out", str(bench / "looks.npz")) == 0
        said = capsys.readouterr().out
        assert all(f"g{number}" in said for number in range(3)) and "100 %" in said and not (bench / "looks.npz").exists()

    def test_a_file_for_each_match_with_what_the_others_teach(self, bench: Path) -> None:
        assert _run(bench, "--each-without-itself", str(bench / "each")) == 0
        assert sorted(path.name for path in (bench / "each").iterdir()) == ["g0.npz", "g1.npz", "g2.npz"]

    def test_a_clip_that_is_not_there_is_said(self, bench: Path, capsys: pytest.CaptureFixture[str]) -> None:
        (bench / "clips" / "g1-1.mp4").unlink()
        assert _run(bench, "--out", str(bench / "looks.npz")) == 1
        assert "g1-1" in capsys.readouterr().out and not (bench / "looks.npz").exists()
