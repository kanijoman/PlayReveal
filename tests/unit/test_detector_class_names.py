"""Class-name → DetectionClass mapping shared by the local and the Roboflow detectors.

Regression for #112: matching by substring ("ball" in name) turned COCO's «baseball bat»
and «baseball glove» into balls, and the two detectors classified the same name differently.
"""

from __future__ import annotations

import pytest

from playreveal.detection.class_names import class_for_name
from playreveal.detection.detector import _build_class_map
from playreveal.detection.models import DetectionClass

pytestmark = pytest.mark.unit

_NAMES = [
    ("person", DetectionClass.PLAYER),
    ("Player", DetectionClass.PLAYER),
    ("basketball player", DetectionClass.PLAYER),
    ("referee", DetectionClass.PLAYER),
    ("ref", DetectionClass.PLAYER),
    ("sports ball", DetectionClass.BALL),
    ("ball", DetectionClass.BALL),
    ("Basketball", DetectionClass.BALL),
    ("  Ball ", DetectionClass.BALL),
    ("baseball bat", None),
    ("baseball glove", None),
    ("tennis racket", None),
    ("frisbee", None),
    ("football helmet", None),
    ("", None),
]


@pytest.mark.parametrize(("name", "expected"), _NAMES)
def test_both_detectors_classify_a_name_the_same_way_regression(name: str, expected: DetectionClass | None) -> None:
    assert class_for_name(name) == expected
    assert _build_class_map({7: name}) == ({} if expected is None else {7: expected})


# The COCO names around the two that matter (ids as in yolov8n.pt).
_COCO = {0: "person", 1: "bicycle", 29: "frisbee", 32: "sports ball", 33: "kite", 34: "baseball bat",
         35: "baseball glove", 36: "skateboard", 38: "tennis racket", 77: "teddy bear"}


def test_coco_names_map_only_person_and_sports_ball_regression() -> None:
    assert _build_class_map(_COCO) == {0: DetectionClass.PLAYER, 32: DetectionClass.BALL}


def test_model_without_any_recognised_class_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Review of #143: a custom model labelled only «Ball 2» silently lost every detection."""
    with caplog.at_level("WARNING"):
        assert _build_class_map({0: "Ball 2", 1: "Hoop"}) == {}
    assert "no recognised class" in caplog.text
