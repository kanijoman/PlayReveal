"""Several frames seen by the model at once (#60): as many results, in order, and a failure costs only its frame."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from playreveal.detection.detector import Detector, Found
from playreveal.detection.models import DetectionClass
from playreveal.detection.rfdetr_detector import RfDetrPlayerDetector
from playreveal.detection.roboflow_detector import RoboflowPlayerDetector
from playreveal.detection.yolo_detector import PlayerDetector
from playreveal.ingestion.preprocessor import ProcessedFrame
from tests.conftest import fake_box, fake_yolo
from tests.unit.test_detector import _make_processed_frame
from tests.unit.test_rfdetr_detector import _detector, _result

pytestmark = pytest.mark.unit


def _frames(count: int) -> list[ProcessedFrame]:
    """Each with its number as its brightness."""
    frames = [_make_processed_frame(i, 40.0 * i) for i in range(count)]
    for i, frame in enumerate(frames):
        frame.source_frame.bgr[:] = i
    return frames


class OneInEach(Detector):
    """Finds somebody in each frame, unless the model is asked for one of the *broken* ones."""

    def __init__(self, broken: Sequence[int] = ()) -> None:
        super().__init__(0.45)
        self.asked: list[list[int]] = []
        self._broken = broken

    def load(self) -> None: ...

    def _find(self, frames: Sequence[ProcessedFrame]) -> list[list[Found]]:
        numbers = [frame.source_frame.index for frame in frames]
        self.asked.append(numbers)
        if set(numbers) & set(self._broken):
            raise RuntimeError("CUDA out of memory")
        return [[((10.0 * n, 0.0, 10.0 * n + 5, 20.0), DetectionClass.PLAYER, 0.9)] for n in numbers]


class TestAnyDetector:
    def test_each_frame_has_its_own_result_in_order(self) -> None:
        detector = OneInEach()
        found = detector.detect_batch(_frames(3))
        assert detector.asked == [[0, 1, 2]]
        assert [(b.frame_idx, b.timestamp_ms, [d.bbox.x_min for d in b.detections]) for b in found] == [
            (0, 0.0, [0.0]), (1, 40.0, [10.0]), (2, 80.0, [20.0])]
        assert (detector.failures.frames, detector.failures.failed) == (3, 0)

    def test_a_frame_that_fails_does_not_take_the_others_with_it(self) -> None:
        detector = OneInEach(broken=[1])
        found = detector.detect_batch(_frames(3))
        assert [(b.frame_idx, len(b.detections)) for b in found] == [(0, 1), (1, 0), (2, 1)]
        assert (detector.failures.frames, detector.failures.failed) == (3, 1)
        assert detector.failures.first_error == "RuntimeError: CUDA out of memory"

    def test_no_frames_are_not_asked_for(self) -> None:
        detector = OneInEach()
        assert detector.detect_batch([]) == [] and detector.asked == []

    def test_one_frame_alone_is_a_batch_of_one(self) -> None:
        [frame] = _frames(1)
        assert OneInEach().detect(frame) == OneInEach().detect_batch([frame])[0]


class TestOneCallToTheModel:
    def test_rfdetr(self, tmp_path: Path) -> None:
        model = MagicMock()
        model.predict.return_value = [_result([(10 * i, 0, 10 * i + 5, 20, 0.9, 1)] * i) for i in range(3)]
        found = _detector(model, tmp_path).detect_batch(_frames(3))
        assert [len(batch.detections) for batch in found] == [0, 1, 2]
        ((pictures,), _), = model.predict.call_args_list
        assert [int(picture[0, 0, 0]) for picture in pictures] == [0, 1, 2]

    def test_yolo(self, weights_file: Path) -> None:
        model = fake_yolo(lambda number: [fake_box([0, 0, 5, 20])] * number)
        with patch("ultralytics.YOLO", return_value=model):
            found = PlayerDetector(weights_file).detect_batch(_frames(3))
        assert [len(batch.detections) for batch in found] == [0, 1, 2]
        ((pictures,), _), = model.predict.call_args_list
        assert [int(picture[0, 0, 0]) for picture in pictures] == [0, 1, 2]

    def test_except_the_hosted_one_whose_requests_are_not_repeated(self) -> None:
        """Each one is paid for: when one fails, the others have already been answered."""
        detector = RoboflowPlayerDetector(model_id="m/1", api_key="k")
        detector._client = MagicMock()
        detector._client.infer.side_effect = [{}, ConnectionError("no route"), {}]
        assert [batch.frame_idx for batch in detector.detect_batch(_frames(3))] == [0, 1, 2]
        assert detector._client.infer.call_count == 3
        assert (detector.failures.frames, detector.failures.failed) == (3, 1)


@pytest.mark.parametrize(("device", "expected"), [("cuda", [("cuda", "torch.float16")]), ("cuda:0", [("cuda", "torch.float16")]),
                                                  ("cpu", []), ("mps", [])])
def test_rfdetr_computes_in_half_precision_only_on_the_gpu(
    device: str, expected: list[tuple[str, str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    on, seen = [], []

    @contextmanager
    def autocast(kind: str, dtype: object) -> Iterator[None]:
        on.append((kind, str(dtype)))
        yield
        on.pop()

    def predict(pictures: list[np.ndarray], **_: object) -> list[object]:
        seen.extend(on)
        return [_result([]) for _ in pictures]

    monkeypatch.setattr(torch, "autocast", autocast)
    model = MagicMock()
    model.predict.side_effect = predict
    detector: RfDetrPlayerDetector = _detector(model, tmp_path)
    detector._device = device
    detector.detect_batch(_frames(2))
    assert seen == expected and on == []


Batches = Callable[[int], list[int]]


@pytest.fixture()
def batches_of(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Batches:
    """How many frames at once an analysis of fifty gives the detector when it is told to give it *size*."""
    from playreveal.config import Phase1Config
    from playreveal.pipeline.phase1 import Phase1Pipeline
    from tests.functional.test_phase1_pipeline import _make_video_file

    def run(size: int) -> list[int]:
        detector = OneInEach()
        monkeypatch.setattr("playreveal.pipeline.phase1.build_detector", lambda _: detector)
        cfg = Phase1Config(output_dir=tmp_path, auto_calibration=False, detection_batch_size=size)
        result = Phase1Pipeline(cfg).run(_make_video_file(tmp_path))
        assert result.success and result.quality_report is not None and result.quality_report.total_frames == 50
        assert [n for numbers in detector.asked for n in numbers] == list(range(50))
        return [len(numbers) for numbers in detector.asked]

    return run


@pytest.mark.parametrize(("size", "expected"), [(8, [8] * 6 + [2]), (1, [1] * 50), (64, [50])])
def test_the_analysis_gives_them_in_batches_and_leaves_none_out(batches_of: Batches, size: int, expected: list[int]) -> None:
    assert batches_of(size) == expected
