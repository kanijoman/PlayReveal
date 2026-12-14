"""Team clusterer uses K-means on HSV colour samples to separate teams.

Single responsibility: clustering. The mapping of clusters to team labels
is done externally (by the user via the UI).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.cluster import KMeans

# Module-level names exposed for monkeypatching in tests.
try:
    from transformers import CLIPModel, CLIPProcessor
except ImportError:  # pragma: no cover
    CLIPModel = None  # type: ignore[assignment,misc]
    CLIPProcessor = None  # type: ignore[assignment,misc]

from playreveal.identification.models import (
    JerseyColor,
    PlayerColorSample,
    TeamClusterResult,
)

if TYPE_CHECKING:
    from playreveal.db.models import TeamLabel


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
        features = np.array([s.color.as_array() for s in samples], dtype=np.float32)
        km = KMeans(
            n_clusters=self._n_clusters,
            random_state=self._random_state,
            n_init=3,  # 3 restarts sufficient for k=3 on small HSV datasets
        )
        km.fit(features)
        centers = [
            JerseyColor(
                h_mean=float(c[0]),
                s_mean=float(c[1]),
                v_mean=float(c[2]),
                h_std=0.0,
            )
            for c in km.cluster_centers_
        ]
        return TeamClusterResult(
            n_clusters=self._n_clusters,
            cluster_centers=centers,
            assignments=km.labels_.tolist(),
            inertia=float(km.inertia_),
        )

    def predict_team(self, color: JerseyColor, result: TeamClusterResult) -> int:
        """Return the cluster index of the nearest centroid (Euclidean in HSV)."""
        vec = np.array(color.as_array(), dtype=np.float32)
        centers = np.array([c.as_array() for c in result.cluster_centers], dtype=np.float32)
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

        model_id = "patrickjohncyh/fashion-clip"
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

        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id)

        inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)

        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        return label_order[best_idx], float(probs[best_idx])
