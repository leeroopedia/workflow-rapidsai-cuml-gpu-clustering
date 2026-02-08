"""
GPU-accelerated DBSCAN clustering using cuML.

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) groups
together points that are closely packed and marks outliers as noise (-1).
It does not require specifying the number of clusters in advance.

cuML API reference:
    cuml.cluster.DBSCAN(eps=0.5, min_samples=5, metric='euclidean',
                        algorithm='brute', max_mbytes_per_batch=None,
                        calc_core_sample_indices=True)
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.clustering.base import BaseClusterer

logger = logging.getLogger(__name__)


class DBSCANClusterer(BaseClusterer):
    """Wrapper around cuML DBSCAN with scikit-learn-compatible API.

    Args:
        eps: Maximum distance between two samples in the same neighborhood.
        min_samples: Minimum number of samples in a neighborhood to form
            a core point.
        metric: Distance metric ('euclidean', 'cosine', or 'precomputed').
        algorithm: Nearest-neighbor algorithm ('brute').
        max_mbytes_per_batch: Maximum memory (MB) per distance computation
            batch. None for automatic selection.
        calc_core_sample_indices: Whether to compute core sample indices.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = "euclidean",
        algorithm: str = "brute",
        max_mbytes_per_batch: Optional[float] = None,
        calc_core_sample_indices: bool = True,
    ) -> None:
        super().__init__(
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            algorithm=algorithm,
            max_mbytes_per_batch=max_mbytes_per_batch,
            calc_core_sample_indices=calc_core_sample_indices,
        )

    def _create_model(self) -> Any:
        """Instantiate the cuML DBSCAN estimator."""
        try:
            from cuml.cluster import DBSCAN

            logger.info("Using cuML DBSCAN (GPU)")
        except ImportError:
            from sklearn.cluster import DBSCAN

            logger.warning("cuML not available, falling back to sklearn DBSCAN (CPU)")
            params = {
                k: v
                for k, v in self.params.items()
                if k not in ("max_mbytes_per_batch", "calc_core_sample_indices")
            }
            return DBSCAN(**params)

        return DBSCAN(**self.params)

    def fit(self, X: np.ndarray) -> "DBSCANClusterer":
        """Fit DBSCAN to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            self
        """
        self.model = self._create_model()
        logger.info(
            "Fitting DBSCAN with eps=%.4f, min_samples=%d on %d samples",
            self.params["eps"],
            self.params["min_samples"],
            X.shape[0],
        )
        self.model.fit(X)

        labels = self.model.labels_
        if hasattr(labels, "to_numpy"):
            labels = labels.to_numpy()
        elif hasattr(labels, "get"):
            labels = labels.get()
        self.labels_ = np.asarray(labels, dtype=np.int32)

        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = int(np.sum(self.labels_ == -1))
        logger.info(
            "DBSCAN found %d clusters and %d noise points", n_clusters, n_noise
        )
        return self

    def get_results(self) -> Dict[str, Any]:
        """Return DBSCAN-specific results.

        Returns:
            Dictionary with n_clusters, n_noise, core_sample_indices info,
            and labels.
        """
        if self.model is None:
            return {}

        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = int(np.sum(self.labels_ == -1))

        core_indices = getattr(self.model, "core_sample_indices_", None)
        n_core = 0
        if core_indices is not None:
            if hasattr(core_indices, "__len__"):
                n_core = len(core_indices)

        return {
            "algorithm": "DBSCAN",
            "eps": self.params["eps"],
            "min_samples": self.params["min_samples"],
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "n_core_samples": n_core,
            "labels": self.labels_,
        }
