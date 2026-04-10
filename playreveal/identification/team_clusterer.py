"""Team clusterer uses K-means on HSV colour samples to separate teams.

Single responsibility: clustering. The mapping of clusters to team labels
is done externally (by the user via the UI).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from playreveal.identification.models import (
    JerseyColor,
    PlayerColorSample,
    TeamClusterResult,
)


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
