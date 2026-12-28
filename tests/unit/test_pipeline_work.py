"""What an analysis leaves done for the next one (#17): it is found again if nothing it depends on has changed, and only then."""

from __future__ import annotations

import ast
import os
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from playreveal.config import CameraConfig, CourtModelsConfig, MotionConfig, Phase1Config
from playreveal.pipeline import work
from playreveal.pipeline.work import (
    TRACKING,
    WATCHING,
    Stage,
    WorkFolders,
    code_of,
    read_arrays,
    read_table,
    work_folders,
    write_arrays,
    write_table,
)

pytestmark = pytest.mark.unit

_ARRAYS = {"instants": np.array([0.0, 40.0]), "views": np.zeros((2, 3, 4), np.uint8), "why": np.array("no se ve la pista")}
_TABLE = pl.DataFrame({"frame_idx": [0, 0, 1], "confidence": [0.5, None, 0.9]}, schema={"frame_idx": pl.Int32, "confidence": pl.Float32})


class TestFiles:
    def test_what_is_written_is_read_as_it_was(self, tmp_path: Path) -> None:
        write_arrays(tmp_path / "watching" / "a.npz", _ARRAYS)
        write_table(tmp_path / "watching" / "a.parquet", _TABLE)
        read = read_arrays(tmp_path / "watching" / "a.npz")
        assert read is not None and list(read) == list(_ARRAYS)
        assert all(np.array_equal(read[name], array) and read[name].dtype == array.dtype for name, array in _ARRAYS.items())
        table = read_table(tmp_path / "watching" / "a.parquet")
        assert table is not None and table.equals(_TABLE) and table.schema == _TABLE.schema

    def test_a_file_can_be_written_again_while_what_was_read_from_it_is_in_use(self, tmp_path: Path) -> None:
        """Windows does not let go of a file that is mapped into memory."""
        path = tmp_path / "a.parquet"
        write_table(path, _TABLE)
        in_use = read_table(path)
        write_table(path, _TABLE.head(1))
        again = read_table(path)
        assert in_use is not None and in_use.height == 3 and again is not None and again.height == 1

    @pytest.mark.parametrize("left", [None, b"", b"PK\x03\x04 cut short", b"anything else"])
    def test_what_is_not_there_or_cannot_be_read_is_not_taken_for_done(self, tmp_path: Path, left: bytes | None) -> None:
        """The computer went off while it was being written."""
        for name in ("a.npz", "a.parquet"):
            if left is not None:
                (tmp_path / name).write_bytes(left)
        assert read_arrays(tmp_path / "a.npz") is None and read_table(tmp_path / "a.parquet") is None

    def test_an_analysis_that_cannot_leave_anything_goes_on(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        """A full disk would only make it start again, if it were interrupted."""
        (tmp_path / "taken").write_text("a file where the folder should be", encoding="utf-8")
        write_arrays(tmp_path / "taken" / "a.npz", _ARRAYS)
        assert "a.npz" in caplog.text


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    path = tmp_path / "match.mp4"
    path.write_bytes(b"a match")
    return path


@pytest.fixture()
def cfg(tmp_path: Path) -> Phase1Config:
    for name in ("rf-detr-small.pth", "lines.pt"):
        (tmp_path / name).write_bytes(b"weights")
    return Phase1Config(device="cpu", rfdetr_weights_dir=tmp_path, court_models=CourtModelsConfig(line_weights=tmp_path / "lines.pt"))


def _done_again(before: WorkFolders, after: WorkFolders) -> set[str]:
    return {stage for stage in WorkFolders._fields if getattr(before, stage) != getattr(after, stage)}


class TestWhatIsDoneAgain:
    @pytest.mark.parametrize(("change", "expected"), [
        ({}, set()),
        ({"confidence_threshold": 0.3}, {"watching", "tracking"}),
        ({"camera": CameraConfig(sample_every_s=0.1)}, {"watching", "tracking"}),
        ({"tracker_max_age": 10}, {"tracking"}),
        ({"motion": MotionConfig(window_s=0.5), "min_track_frames": 3, "output_dir": Path("elsewhere")}, set()),
    ])
    def test_a_setting_undoes_the_steps_that_read_it_and_those_after_them(
        self, video: Path, cfg: Phase1Config, change: dict[str, object], expected: set[str]
    ) -> None:
        before = work_folders(Path("results"), video, cfg)
        assert _done_again(before, work_folders(Path("results"), video, cfg.model_copy(update=change))) == expected

    @pytest.mark.parametrize("name", ["match.mp4", "rf-detr-small.pth", "lines.pt"])
    def test_so_does_another_video_or_other_weights_with_the_same_name(
        self, tmp_path: Path, video: Path, cfg: Phase1Config, name: str
    ) -> None:
        before = work_folders(Path("results"), video, cfg)
        os.utime(tmp_path / name, (1, 1))
        later = work_folders(Path("results"), video, cfg)
        (tmp_path / name).write_bytes(b"longer than the one before")
        os.utime(tmp_path / name, (1, 1))
        assert _done_again(before, later) == _done_again(later, work_folders(Path("results"), video, cfg)) == {"watching", "tracking"}

    def test_weights_that_arrive_count(self, tmp_path: Path, video: Path, cfg: Phase1Config) -> None:
        """Without those of the lines the court is not found, and that is kept too."""
        with_them = work_folders(Path("results"), video, cfg)
        (tmp_path / "lines.pt").unlink()
        assert _done_again(with_them, work_folders(Path("results"), video, cfg)) == {"watching", "tracking"}

    def test_so_does_a_library_of_another_version(self, video: Path, cfg: Phase1Config, monkeypatch: pytest.MonkeyPatch) -> None:
        before = work_folders(Path("results"), video, cfg)
        monkeypatch.setattr(metadata, "distributions", lambda: [SimpleNamespace(name="torch", version="99.0")])
        assert _done_again(before, work_folders(Path("results"), video, cfg)) == {"watching", "tracking"}

    @pytest.mark.parametrize(("module", "expected"), [
        ("playreveal.camera.links", {"watching", "tracking"}), ("playreveal.tracking.tracker", {"tracking"}), ("playreveal.metrics.quality", set())])
    def test_so_does_the_code_of_a_step_wherever_it_is(
        self, video: Path, cfg: Phase1Config, monkeypatch: pytest.MonkeyPatch, module: str, expected: set[str]
    ) -> None:
        before = work_folders(Path("results"), video, cfg)
        monkeypatch.setattr(work, "code_of", lambda modules: {n: t + b"# changed" * (n == module) for n, t in code_of(modules).items()})
        assert _done_again(before, work_folders(Path("results"), video, cfg)) == expected


@pytest.mark.parametrize("stage", [WATCHING, TRACKING], ids=lambda stage: stage.name)
def test_no_step_reads_a_setting_that_is_said_to_be_only_of_later_ones(stage: Stage) -> None:
    """It would go on with what it found with the setting of before. One that is not listed only makes it start again."""
    code = code_of(stage.code)
    read = {node.attr for text in code.values() for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Attribute)}
    assert not read & stage.later and stage.later <= set(Phase1Config.model_fields)
    assert set(stage.code) < set(code)


def test_only_what_the_last_analysis_used_is_left(tmp_path: Path, video: Path, cfg: Phase1Config) -> None:
    """Half a gigabyte a match, each time that a setting changed."""
    old, new = (work_folders(tmp_path, video, cfg.model_copy(update={"confidence_threshold": c})) for c in (0.3, 0.4))
    for folders in (old, new):
        write_arrays(folders.watching / "0.npz", _ARRAYS)
        write_table(folders.tracking / "tracks.parquet", _TABLE)
    new.tidy()
    assert sorted(new.watching.parent.iterdir()) == sorted(new)
    assert read_arrays(new.watching / "0.npz") is not None


def test_there_may_be_nothing_to_tidy(tmp_path: Path, video: Path, cfg: Phase1Config) -> None:
    work_folders(tmp_path, video, cfg).tidy()
