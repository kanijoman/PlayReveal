"""Exact class-name table shared by every detector (local YOLO weights and Roboflow).

Matching by substring ("ball" in name) turned COCO's «baseball bat» / «baseball glove» and
any «football …» into balls (#112). Names are matched whole, after normalisation.
"""

from __future__ import annotations

import logging

from playreveal.detection.models import DetectionClass

logger = logging.getLogger(__name__)

# Referees count as PLAYER at detection time: telling them apart is the identity stage's job.
CLASS_BY_NAME: dict[str, DetectionClass] = {
    **dict.fromkeys(
        ("person", "player", "basketball player", "referee", "ref", "jugador", "arbitro", "árbitro"),
        DetectionClass.PLAYER,
    ),
    **dict.fromkeys(
        ("ball", "basketball", "sports ball", "balon", "balón"),
        DetectionClass.BALL,
    ),
}


def class_for_name(name: str) -> DetectionClass | None:
    """Map a model class name to a DetectionClass, or None when the class is not ours."""
    return CLASS_BY_NAME.get(" ".join(name.lower().replace("_", " ").replace("-", " ").split()))


def class_map(names: dict[int, str]) -> dict[int, DetectionClass]:
    """What each class number of a model is, from the names it gives them; those that are not ours are left out."""
    mapping = {number: cls for number, name in names.items() if (cls := class_for_name(name)) is not None}
    if names and not mapping:
        logger.warning("Model has no recognised class (names: %s): every detection will be ignored", sorted(names.values()))
    return mapping
