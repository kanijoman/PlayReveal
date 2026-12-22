"""Inference of the court models: landmark keypoints and line classes (#173). Models mocked at the boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from playreveal.config import CourtModelsConfig, Phase1Config
from playreveal.court.court_lines import LINE_CLASSES
from playreveal.court.court_models import (
    CourtKeypointModel,
    CourtLineModel,
    keypoints_from_pose,
    line_input,
    line_maps_from_logits,
)
from playreveal.court.landmarks import COURT_LANDMARKS

N_KP = len(COURT_LANDMARKS)


def _pose(confidences: dict[int, float]) -> np.ndarray:
    data = np.zeros((N_KP, 3), np.float32)
    for i, conf in confidences.items():
        data[i] = (10.0 * i, 5.0 * i, conf)
    return data


class TestKeypointsFromPose:
    def test_keeps_confident_points_with_their_landmark_id(self) -> None:
        points = keypoints_from_pose(_pose({0: 0.9, 6: 0.31, 7: 0.29}), min_confidence=0.3)
        assert points == {COURT_LANDMARKS[0].id: (0.0, 0.0), COURT_LANDMARKS[6].id: (60.0, 30.0)}

    def test_empty_when_nothing_is_confident(self) -> None:
        assert keypoints_from_pose(_pose({}), min_confidence=0.3) == {}

    def test_wrong_number_of_points_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="25"):
            keypoints_from_pose(np.zeros((17, 3)), min_confidence=0.3)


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


class TestLineMapsFromLogits:
    def test_distance_and_probability_per_line_class(self) -> None:
        logits = np.zeros((len(LINE_CLASSES), 20, 30), np.float32)
        logits[0] = 5.0
        logits[3, 10, :] = 10.0  # a halfway line along row 10
        maps = line_maps_from_logits(logits, scale=0.5)
        assert maps.scale == 0.5
        assert maps.distance.shape == (len(LINE_CLASSES) - 1, 20, 30)
        assert maps.distance[2, 10, 4] == 0.0
        assert maps.distance[2, 14, 4] == pytest.approx(4.0, abs=0.5)
        assert maps.probability is not None
        assert maps.probability[2, 10, 4] > 0.99
        assert maps.probability[2, 0, 0] < 0.01


class _FakeYolo:
    def __init__(self, data: np.ndarray | None) -> None:
        self.data, self.calls = data, []

    def predict(self, image: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append(kwargs)
        if self.data is None:
            return [SimpleNamespace(keypoints=None)]
        return [SimpleNamespace(keypoints=SimpleNamespace(data=[_Tensor(self.data)]))]


class _Tensor:
    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.a


class TestCourtKeypointModel:
    def test_missing_weights_name_the_path(self, tmp_path: Path) -> None:
        model = CourtKeypointModel(tmp_path / "none.pt", CourtModelsConfig(), device="cpu")
        with pytest.raises(FileNotFoundError, match="none.pt"):
            model.predict(np.zeros((10, 10, 3), np.uint8))

    def test_predicts_confident_landmarks(self) -> None:
        fake = _FakeYolo(_pose({4: 0.8}))
        cfg = CourtModelsConfig(keypoint_imgsz=640)
        model = CourtKeypointModel(Path("unused.pt"), cfg, device="cpu", loader=lambda: fake)
        assert model.predict(np.zeros((10, 10, 3), np.uint8)) == {COURT_LANDMARKS[4].id: (40.0, 20.0)}
        assert fake.calls[0]["imgsz"] == 640

    def test_no_court_found(self) -> None:
        model = CourtKeypointModel(Path("unused.pt"), CourtModelsConfig(), device="cpu", loader=lambda: _FakeYolo(None))
        assert model.predict(np.zeros((10, 10, 3), np.uint8)) == {}


class TestCourtLineModel:
    def test_missing_weights_name_the_path(self, tmp_path: Path) -> None:
        model = CourtLineModel(tmp_path / "lines.pt", CourtModelsConfig(), device="cpu")
        with pytest.raises(FileNotFoundError, match="lines.pt"):
            model.maps(np.zeros((10, 10, 3), np.uint8))

    def test_works_at_the_configured_width_and_crops_the_padding(self) -> None:
        seen: list[tuple[int, ...]] = []

        def network(x: np.ndarray) -> np.ndarray:
            seen.append(x.shape)
            logits = np.zeros((len(LINE_CLASSES), *x.shape[1:]), np.float32)
            logits[0] = 1.0
            return logits

        cfg = CourtModelsConfig(line_work_width=480)
        model = CourtLineModel(Path("unused.pt"), cfg, device="cpu", loader=lambda: network)
        maps = model.maps(np.zeros((300, 960, 3), np.uint8))
        assert maps.scale == pytest.approx(0.5)
        assert seen == [(3, 160, 480)]  # 150 rows padded to 160
        assert maps.distance.shape == (len(LINE_CLASSES) - 1, 150, 480)


def test_phase1_config_carries_the_court_models() -> None:
    assert Phase1Config().court_models == CourtModelsConfig()
