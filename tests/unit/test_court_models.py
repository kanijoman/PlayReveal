"""Inference of the court line model (#173). The network is replaced at its boundary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from playreveal.config import CourtModelsConfig, Phase1Config
from playreveal.court.court_models import CourtLineModel, line_input


class TestLineInput:
    def test_pads_to_a_multiple_of_32_and_normalises(self) -> None:
        bgr = np.full((50, 70, 3), 255, np.uint8)
        x = line_input(bgr)
        assert x.shape == (3, 64, 96)
        assert x.dtype == np.float32
        # white RGB normalised with ImageNet statistics; the padding is grey (114)
        assert x[0, 0, 0] == pytest.approx((255 - 0.485 * 255) / (0.229 * 255), rel=1e-4)
        assert x[0, 63, 95] == pytest.approx((114 - 0.485 * 255) / (0.229 * 255), rel=1e-4)

    def test_channel_order_is_rgb(self) -> None:
        bgr = np.zeros((32, 32, 3), np.uint8)
        bgr[..., 2] = 255  # red in BGR
        x = line_input(bgr)
        assert x[0].mean() > x[2].mean()


class TestCourtLineModel:
    def test_missing_weights_name_the_path(self, tmp_path: Path) -> None:
        model = CourtLineModel(tmp_path / "lines.pt", CourtModelsConfig(), device="cpu")
        with pytest.raises(FileNotFoundError, match="lines.pt"):
            model.labels(np.zeros((10, 10, 3), np.uint8))

    @pytest.mark.parametrize("width", [480, 1280])
    def test_the_class_of_each_pixel_at_the_configured_width_without_the_padding(self, width: int) -> None:
        """Wider than the video too: thin lines are found better enlarged."""
        seen: list[tuple[int, ...]] = []

        def network(x: np.ndarray) -> np.ndarray:
            seen.append(x.shape)
            classes = np.zeros(x.shape[1:], np.uint8)
            classes[: x.shape[1] // 2] = 3
            return classes

        cfg = CourtModelsConfig(line_work_width=width)
        labels = CourtLineModel(Path("unused.pt"), cfg, device="cpu", loader=lambda: network).labels(np.zeros((300, 960, 3), np.uint8))
        height = round(300 * width / 960)
        assert seen == [(3, -(-height // 32) * 32, width)]  # rows padded to a multiple of 32
        assert labels.shape == (height, width) and labels.dtype == np.uint8 and labels[0, 0] == 3 and labels[-1, -1] == 0

    def test_the_lines_stay_where_the_network_draws_them(self) -> None:
        """The first weights drew them two rows too low, and all were moved up (#187): those of #188 do not."""
        def network(x: np.ndarray) -> np.ndarray:
            classes = np.zeros(x.shape[1:], np.uint8)
            classes[40] = 1
            classes[50:] = 2  # on the padding, which is not part of the picture
            return classes

        cfg = CourtModelsConfig(line_work_width=64)
        labels = CourtLineModel(Path("unused.pt"), cfg, device="cpu", loader=lambda: network).labels(np.zeros((50, 64, 3), np.uint8))
        assert labels.shape == (50, 64)
        assert np.flatnonzero(labels.any(axis=1)).tolist() == [40]


def test_phase1_config_carries_the_court_models() -> None:
    assert Phase1Config().court_models == CourtModelsConfig()
