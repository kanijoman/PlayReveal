"""scripts/download_models.py and its parts (``roboflow_api``, ``yolo_dataset``): no secret in errors,
a dataset streamed to disk with progress, and the pure helpers. ``requests`` is simulated."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import download_models  # noqa: E402
import roboflow_api  # noqa: E402
import yolo_dataset  # noqa: E402

KEY = "rf_SECRET_KEY_123"


class _Response:
    def __init__(self, status: int = 200, payload: Any = None, content: bytes = b"") -> None:
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self._content = content
        self.text = str(self._payload)
        self.headers = {"content-length": str(len(content))}

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def json(self) -> Any:
        return self._payload

    def iter_content(self, chunk_size: int = 1) -> Any:
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(
                f"{self.status_code} Client Error: Not Found for url: "
                f"https://api.roboflow.com/ws/proj?api_key={KEY}"
            )

    @property
    def content(self) -> bytes:  # the old code read the whole zip through this
        raise AssertionError("the dataset must be streamed to disk, not loaded with .content")


@pytest.fixture()
def fake_requests(monkeypatch: pytest.MonkeyPatch):
    """Replace ``requests.request`` with a scripted queue of responses or exceptions."""
    queue: list[Any] = []
    calls: list[dict[str, Any]] = []

    def request(method: str, url: str, **kwargs: Any) -> Any:
        calls.append({"method": method, "url": url, **kwargs})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(requests, "request", request)
    return queue, calls


class TestTheKeyNeverReachesAnError:
    def test_an_http_error_is_reported_without_the_key_regression(self, fake_requests) -> None:
        """Symptom: raise_for_status() put `...?api_key=<key>` in the console and the log."""
        queue, _ = fake_requests
        queue.append(_Response(404))
        with pytest.raises(roboflow_api.RoboflowError) as err:
            roboflow_api.export_link(KEY, "ws", "proj", 3)
        assert KEY not in str(err.value) and "api_key" not in str(err.value)
        assert "404" in str(err.value)
        assert err.value.__cause__ is None and err.value.__context__ is None

    def test_a_connection_error_is_reported_without_the_key_regression(self, fake_requests) -> None:
        """The connection errors of requests quote the URL with its query too."""
        queue, _ = fake_requests
        queue.append(requests.ConnectionError(f"Max retries exceeded with url: /ws/proj?api_key={KEY}"))
        with pytest.raises(roboflow_api.RoboflowError) as err:
            roboflow_api.export_link(KEY, "ws", "proj", 3)
        assert KEY not in str(err.value)
        assert err.value.__cause__ is None and err.value.__context__ is None  # nothing keeps the original

    def test_main_prints_an_error_without_the_key_and_exits(
        self, fake_requests, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        queue, _ = fake_requests
        queue.append(_Response(404))
        monkeypatch.setenv("ROBOFLOW_API_KEY", KEY)
        monkeypatch.setenv("ROBOFLOW_VERSION", "3")
        monkeypatch.setattr(download_models, "MODELS_DIR", tmp_path)
        with pytest.raises(SystemExit) as exit_info:
            download_models.main(["--skip-train"])
        shown = capsys.readouterr()
        assert KEY not in shown.out + shown.err + str(exit_info.value)
        assert exit_info.value.code not in (0, None)


class TestVersionIdFromTheGenerationResponse:
    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            ({"version": 7}, 7),
            ({"version": "ws/proj/7"}, 7),
            ({"version": {"id": "ws/proj/12"}}, 12),
            ({"id": "ws/proj/4"}, 4),
            ({"versionId": 9}, 9),
            ({"version": "latest"}, None),
            ({}, None),
        ],
    )
    def test_parse_version_id(self, payload: dict[str, Any], expected: int | None) -> None:
        assert roboflow_api.parse_version_id(payload) == expected


class TestDatasetDownload:
    def test_the_zip_is_streamed_to_disk_with_progress(
        self, fake_requests, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        queue, calls = fake_requests
        payload = b"x" * 5000
        queue.append(_Response(200, content=payload))
        target = tmp_path / "export.zip"
        yolo_dataset.download_zip("https://files.example/export.zip", target)
        assert target.read_bytes() == payload
        assert calls[0]["stream"] is True
        assert "100%" in capsys.readouterr().err  # tqdm on stderr: a long download shows progress

    def test_extract_dataset_returns_the_data_yaml(self, tmp_path: Path) -> None:
        archive = tmp_path / "export.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("proj-3/data.yaml", "train: ../train/images\nval: ../valid/images\n")
            zf.writestr("proj-3/train/images/a.jpg", "x")
        data_yaml = yolo_dataset.extract_dataset(archive, tmp_path / "out")
        assert data_yaml.name == "data.yaml" and data_yaml.is_file()

    def test_an_archive_without_data_yaml_is_an_error(self, tmp_path: Path) -> None:
        archive = tmp_path / "export.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("readme.txt", "x")
        with pytest.raises(yolo_dataset.DatasetError, match="data.yaml"):
            yolo_dataset.extract_dataset(archive, tmp_path / "out")


class TestPatchedDataYaml:
    def test_paths_become_absolute_and_a_missing_val_falls_back_to_train(self, tmp_path: Path) -> None:
        import yaml

        (tmp_path / "train" / "images").mkdir(parents=True)
        (tmp_path / "data.yaml").write_text(
            "train: ../train/images\nnc: 1\nnames: [ball]\n", encoding="utf-8"
        )
        patched = yolo_dataset.patch_data_yaml(tmp_path / "data.yaml")
        cfg = yaml.safe_load(patched.read_text(encoding="utf-8"))
        assert Path(cfg["train"]).is_absolute() and Path(cfg["train"]).is_dir()
        assert cfg["val"] == cfg["train"]
        assert "test" not in cfg

    def test_missing_train_images_are_an_error(self, tmp_path: Path) -> None:
        (tmp_path / "data.yaml").write_text("train: ../nowhere/images\nval: ../nowhere/images\n", encoding="utf-8")
        with pytest.raises(yolo_dataset.DatasetError, match="train"):
            yolo_dataset.patch_data_yaml(tmp_path / "data.yaml")


def test_the_usage_text_names_the_real_default_output() -> None:
    """Symptom: the docstring said basketball_ball.pt while the default is basketball.pt."""
    assert "models/basketball_ball.pt" not in (download_models.__doc__ or "")


def test_main_is_short_enough_to_read() -> None:
    import inspect

    assert len(inspect.getsource(download_models.main).splitlines()) <= 40
