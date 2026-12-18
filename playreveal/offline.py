"""Keep the product off the network at run time (#108, docs/DECISIONS.md: local compute first).

Ultralytics posts usage events to a third party and fashion-CLIP asks the Hugging Face Hub on every
load. Weights are downloaded on purpose by ``scripts/download_models.py``, never as a side effect of
an analysis or a request, so the runtime paths call these before loading a model.
"""

from __future__ import annotations

import os

_OFFLINE_VARS = ("YOLO_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def enforce_offline() -> None:
    """Default the offline switches of Ultralytics, the Hub and transformers to on.

    Call it before the library is first imported: they read the variables at import time. An
    explicit value in the environment wins, so an operator can still opt out.
    """
    for var in _OFFLINE_VARS:
        os.environ.setdefault(var, "1")


def disable_ultralytics_telemetry() -> None:
    """Switch the usage events off in this process when Ultralytics was imported before the variables.

    In memory only: ``SETTINGS`` would write the user's ``settings.json``, which is not ours to change.
    """
    try:
        from ultralytics.utils.events import events  # noqa: PLC0415 (lazy, heavy)

        events.enabled = False
    except (ImportError, AttributeError):  # a different Ultralytics layout: the variables still apply
        pass
