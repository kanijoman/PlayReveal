"""Pure-numpy fallbacks for heavy ML operations.

These are emergency alternatives used when preferred libraries (scikit-learn)
are unavailable due to ABI mismatches in the deployment environment.
Each function is clearly labelled as a fallback and must not be used when
the primary library is available.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def _kmeans_numpy(pixels: np.ndarray, n_clusters: int, max_iter: int = 100, n_init: int = 5) -> np.ndarray:
    """Pure-numpy K-means fallback — avoids sklearn which has an ABI mismatch in this env.

    Returns centroid array of shape (n_clusters, D).
    """
    import numpy as np

    rng = np.random.default_rng(42)
    best_centers: np.ndarray | None = None
    best_inertia = float("inf")

    for _ in range(n_init):
        idx = rng.choice(len(pixels), n_clusters, replace=False)
        centers = pixels[idx].astype(np.float64)
        labels = np.zeros(len(pixels), dtype=np.intp)

        for _ in range(max_iter):
            # (N, K, D) broadcast — works well for small K and moderate N
            diffs = pixels[:, np.newaxis, :].astype(np.float64) - centers[np.newaxis, :, :]
            sq_dists = (diffs ** 2).sum(axis=2)          # (N, K)
            new_labels = sq_dists.argmin(axis=1)          # (N,)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(n_clusters):
                mask = labels == k
                if mask.any():
                    centers[k] = pixels[mask].mean(axis=0)

        inertia = float(sum(
            float(((pixels[labels == k].astype(np.float64) - centers[k]) ** 2).sum())
            for k in range(n_clusters)
        ))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()

    assert best_centers is not None
    return best_centers
