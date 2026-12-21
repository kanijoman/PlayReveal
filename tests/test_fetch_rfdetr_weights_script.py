"""scripts/fetch_rfdetr_weights.py: the checkpoint is fetched on purpose, never during a run (#16, #108)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from playreveal.detection.rfdetr_detector import RFDETR_WEIGHTS

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_rfdetr_weights.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_rfdetr_weights_script", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_rfdetr_weights_script"] = module
    spec.loader.exec_module(module)
    return module


def test_builds_the_model_once_so_rfdetr_downloads_the_checkpoint(tmp_path: Path) -> None:
    def build(**kwargs: str) -> None:  # what RF-DETR does: write the checkpoint where it is told
        Path(kwargs["pretrain_weights"]).write_bytes(b"w")

    constructor = MagicMock(side_effect=build)
    with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRNano=constructor)}):
        code = _load_script().main(["--size", "nano", "--weights-dir", str(tmp_path)])
    assert code == 0 and (tmp_path / RFDETR_WEIGHTS["nano"]).is_file()


def test_an_existing_checkpoint_is_not_downloaded_again(tmp_path: Path) -> None:
    (tmp_path / RFDETR_WEIGHTS["small"]).write_bytes(b"w")
    constructor = MagicMock()
    with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRSmall=constructor)}):
        assert _load_script().main(["--size", "small", "--weights-dir", str(tmp_path)]) == 0
    constructor.assert_not_called()


def test_a_failed_download_is_reported_with_exit_code_1(tmp_path: Path) -> None:
    with patch.dict(sys.modules, {"rfdetr": SimpleNamespace(RFDETRSmall=MagicMock())}):
        assert _load_script().main(["--size", "small", "--weights-dir", str(tmp_path)]) == 1
