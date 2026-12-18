"""Team clusterer uses K-means on HSV colour samples to separate teams.

Single responsibility: clustering. The mapping of clusters to team labels
is done externally (by the user via the UI).
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

# Module-level names exposed for monkeypatching in tests.
try:
    from transformers import CLIPModel, CLIPProcessor
except ImportError:  # pragma: no cover
    CLIPModel = None  # type: ignore[assignment,misc]
    CLIPProcessor = None  # type: ignore[assignment,misc]

from playreveal.identification.hsv import cluster_hsv, hsv_features
from playreveal.identification.models import (
    JerseyColor,
    PlayerColorSample,
    TeamClusterResult,
)
from playreveal.offline import enforce_offline

if TYPE_CHECKING:
    from playreveal.db.models import TeamLabel


logger = logging.getLogger(__name__)


class InsufficientSamplesError(ValueError):
    """Raised when there are too few samples to cluster reliably."""


class TeamClusterer:
    """Clusters player colour samples into N groups using K-means.

    n_clusters=3 by default: Team A, Team B, Referees.
    The user assigns labels to each cluster via the UI.
    """

    _MIN_SAMPLES_PER_CLUSTER = 5

    def __init__(self, n_clusters: int = 3, random_state: int = 42) -> None:
        self._n_clusters = n_clusters
        self._random_state = random_state

    def fit(self, samples: list[PlayerColorSample]) -> TeamClusterResult:
        """Cluster samples. Raises InsufficientSamplesError if too few."""
        min_required = self._n_clusters * self._MIN_SAMPLES_PER_CLUSTER
        if len(samples) < min_required:
            raise InsufficientSamplesError(
                f"Need at least {min_required} samples for {self._n_clusters} clusters "
                f"(got {len(samples)})"
            )
        hsv = np.array([s.color.as_array() for s in samples], dtype=np.float64)
        # n_init=3: enough restarts for k=3 on small HSV datasets. Hue-aware (circular) distance.
        centres, labels, inertia = cluster_hsv(
            hsv, n_clusters=self._n_clusters, random_state=self._random_state, n_init=3
        )
        centers = [
            JerseyColor(h_mean=float(c[0]), s_mean=float(c[1]), v_mean=float(c[2]), h_std=0.0)
            for c in centres
        ]
        return TeamClusterResult(
            n_clusters=self._n_clusters,
            cluster_centers=centers,
            assignments=labels.tolist(),
            inertia=inertia,
        )

    def predict_team(self, color: JerseyColor, result: TeamClusterResult) -> int:
        """Return the cluster index of the nearest centroid (hue-aware distance, see hsv.py)."""
        vec = hsv_features(np.array([color.as_array()]))
        centers = hsv_features(np.array([c.as_array() for c in result.cluster_centers]))
        distances = np.linalg.norm(centers - vec, axis=1)
        return int(np.argmin(distances))

    @staticmethod
    def suggest_label(color: JerseyColor) -> tuple[TeamLabel, float]:
        """Return (TeamLabel, confidence) by scoring a synthetic HSV swatch with fashion-CLIP.

        Builds a 64×64 px swatch from *color*, encodes it with
        ``patrickjohncyh/fashion-clip``, and returns the label whose text prompt
        best matches the swatch together with the softmax confidence score.

        All heavy imports (transformers, cv2, PIL, torch) are lazy so the module
        can be imported even when these packages are absent.

        Raises RuntimeError if transformers is not installed.
        """
        import cv2  # noqa: PLC0415 (lazy)
        import numpy as np  # noqa: PLC0415 (lazy)
        import torch  # noqa: PLC0415 (lazy)
        from PIL import Image  # noqa: PLC0415 (lazy)

        from playreveal.db.models import TeamLabel  # noqa: PLC0415 (avoid circular at top)

        if CLIPModel is None or CLIPProcessor is None:  # pragma: no cover
            raise RuntimeError(
                "transformers is required for suggest_label. "
                "Install it with: pip install transformers"
            )

        prompts = [
            "basketball player wearing a colorful team jersey",
            "basketball player wearing a different color jersey",
            "basketball referee wearing a dark uniform",
            "person not playing basketball",
        ]
        label_order = [TeamLabel.TEAM_A, TeamLabel.TEAM_B, TeamLabel.REFEREE, TeamLabel.OTHER]

        # Build 64×64 BGR swatch from the HSV centroid and convert to PIL RGB.
        hsv_patch = np.full(
            (64, 64, 3),
            [color.h_mean, color.s_mean, color.v_mean],
            dtype=np.uint8,
        )
        bgr = cv2.cvtColor(hsv_patch, cv2.COLOR_HSV2BGR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        processor, model = _load_clip()

        inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)

        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        return label_order[best_idx], float(probs[best_idx])


_CLIP_MODEL_ID = "patrickjohncyh/fashion-clip"
_clip_cache: tuple[Any, Any] | None = None
_clip_error: str | None = None
_clip_warned = False
_clip_lock = threading.Lock()


def reset_clip_cache() -> None:
    """Forget the loaded CLIP model and any recorded load failure (tests, model swaps)."""
    global _clip_cache, _clip_error, _clip_warned  # noqa: PLW0603
    _clip_cache, _clip_error, _clip_warned = None, None, False


def _load_clip() -> tuple[Any, Any]:
    """fashion-CLIP processor and model, loaded once per process from the local cache only.

    A failed load is remembered: it is not retried (each retry costs seconds and, online, Hub
    traffic) until reset_clip_cache().
    """
    if _clip_cache is not None:
        return _clip_cache
    with _clip_lock:  # sync endpoints run in a thread pool: one load, the rest wait for it
        return _load_clip_locked()


def _load_clip_locked() -> tuple[Any, Any]:
    global _clip_cache, _clip_error  # noqa: PLW0603
    if _clip_cache is not None:
        return _clip_cache
    if _clip_error is not None:
        raise RuntimeError(_clip_error)
    if CLIPModel is None or CLIPProcessor is None:  # pragma: no cover
        _clip_error = "transformers is required for the team label suggestion (pip install transformers)"
        raise RuntimeError(_clip_error)
    try:
        enforce_offline()
        _clip_cache = (
            CLIPProcessor.from_pretrained(_CLIP_MODEL_ID, local_files_only=True),
            CLIPModel.from_pretrained(_CLIP_MODEL_ID, local_files_only=True),
        )
    except Exception as exc:  # noqa: BLE001 - any load failure means no suggestion
        _clip_error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(_clip_error) from exc
    return _clip_cache


def suggest_label_safe(color: JerseyColor) -> tuple[TeamLabel, float] | None:
    """TeamClusterer.suggest_label, or None when the model is unavailable (warned once per process)."""
    global _clip_warned  # noqa: PLW0603
    try:
        return TeamClusterer.suggest_label(color)
    except Exception as exc:  # noqa: BLE001 - the suggestion is optional
        if not _clip_warned:
            _clip_warned = True
            logger.warning("Team label suggestion unavailable (fashion-CLIP not loadable): %s", exc)
        return None
