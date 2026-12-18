"""Exact class-name table shared by every detector (local YOLO weights and Roboflow).

Matching by substring ("ball" in name) turned COCO's «baseball bat» / «baseball glove» and
any «football …» into balls (#112). Names are matched whole, after normalisation.
"""

from __future__ import annotations

from playreveal.detection.models import DetectionClass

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
