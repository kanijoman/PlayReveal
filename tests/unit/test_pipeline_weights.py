"""Which weights an analysis needs and are not on disk, said when the API starts and not after an upload (#158)."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from playreveal.config import CourtModelsConfig, LooksConfig, Phase1Config
from playreveal.detection.rfdetr_detector import RFDETR_WEIGHTS
from playreveal.pipeline.weights import missing_weights

pytestmark = pytest.mark.unit

_LOOKS = "model.safetensors"


@pytest.fixture()
def cfg(tmp_path: Path) -> Phase1Config:
    return Phase1Config(
        rfdetr_weights_dir=tmp_path, model_path=tmp_path / "yolo.pt", output_dir=tmp_path / "out",
        court_models=CourtModelsConfig(line_weights=tmp_path / "lines.pt"), looks=LooksConfig(weights=tmp_path),
    )


def _names(cfg: Phase1Config) -> set[str]:
    return {path.name for path in missing_weights(cfg)}


class TestMissingWeights:
    def test_those_of_the_detector_and_of_the_court_with_how_to_get_them(self, cfg: Phase1Config) -> None:
        missing = missing_weights(cfg)
        assert {path.name for path in missing} == {RFDETR_WEIGHTS["small"], "lines.pt", _LOOKS}
        how = {path.name: how for path, how in missing.items()}
        assert "fetch_rfdetr_weights.py --size small" in how[RFDETR_WEIGHTS["small"]]
        assert "OPERATIONS" in how["lines.pt"] and "fetch_looks_weights.py" in how[_LOOKS]

    def test_the_ones_on_disk_are_not_missing(self, cfg: Phase1Config, tmp_path: Path) -> None:
        for name in (RFDETR_WEIGHTS["small"], "lines.pt", _LOOKS):
            (tmp_path / name).write_bytes(b"w")
        assert missing_weights(cfg) == {}

    @pytest.mark.parametrize(("settings", "expected"), [
        ({"auto_calibration": False}, {RFDETR_WEIGHTS["small"]}),  # nobody looks for the court
        ({"rfdetr_size": "nano"}, {RFDETR_WEIGHTS["nano"], "lines.pt"}),
        ({"detector_backend": "yolo"}, {"yolo.pt", "lines.pt"}),
        ({"detector_backend": "yolo", "ball_model_path": Path("ball.pt")}, {"yolo.pt", "ball.pt", "lines.pt"}),
        ({"roboflow_model_id": "proj/1"}, {"lines.pt"}),  # the hosted detector has none here
    ])
    def test_only_those_that_the_analysis_would_load(
        self, settings: dict[str, object], expected: set[str], cfg: Phase1Config
    ) -> None:
        assert _names(cfg.model_copy(update=settings)) == expected | {_LOOKS}


class TestApiStart:
    @pytest.fixture()
    def start(self, cfg: Phase1Config, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):  # noqa: ANN201
        """Runs the start of the app (its database aside) and gives the warnings."""
        from playreveal.api import main

        monkeypatch.setattr(main, "get_config", lambda: cfg)
        monkeypatch.setattr(main, "init_db", lambda: None)
        monkeypatch.setattr(main, "reconcile_interrupted", lambda _session: None)

        def run() -> list[str]:
            async def life() -> None:
                async with main._lifespan(main.app):
                    pass

            loop = asyncio.new_event_loop()  # its own: asyncio.run would leave the other tests without theirs
            with caplog.at_level(logging.WARNING):
                loop.run_until_complete(life())
            loop.close()
            return [r.getMessage() for r in caplog.records if r.name.startswith("playreveal")]

        return run

    def test_it_starts_without_them_and_says_what_is_missing(self, start) -> None:  # noqa: ANN001
        warnings = start()
        assert len(warnings) == 3 and "fetch_rfdetr_weights.py" in "".join(warnings) and "lines.pt" in "".join(warnings)

    def test_with_everything_in_place_it_says_nothing(self, start, tmp_path: Path) -> None:  # noqa: ANN001
        for name in (RFDETR_WEIGHTS["small"], "lines.pt", _LOOKS):
            (tmp_path / name).write_bytes(b"w")
        assert start() == []
