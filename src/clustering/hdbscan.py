"""
GPU-accelerated HDBSCAN clustering using cuML.

HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications
with Noise) extends DBSCAN by building a hierarchy of clusters and
extracting a flat partition. It automatically determines the number
of clusters without requiring an eps parameter.

cuML API reference:
    cuml.cluster.HDBSCAN(min_cluster_size=5, min_samples=None,
                         cluster_selection_epsilon=0.0, max_cluster_size=0,
                         metric='euclidean', alpha=1.0,
                         cluster_selection_method='eom',
                         allow_single_cluster=False, prediction_data=False)
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.clustering.base import BaseClusterer

logger = logging.getLogger(__name__)


class HDBSCANClusterer(BaseClusterer):
    """Wrapper around cuML HDBSCAN with scikit-learn-compatible API.

    Args:
        min_cluster_size: Minimum number of samples in a cluster.
        min_samples: Number of samples in a neighborhood for a point to be
            a core point. Defaults to min_cluster_size if None.
        cluster_selection_epsilon: Merge threshold for cluster selection.
        max_cluster_size: Maximum cluster size (0 for no limit).
        metric: Distance metric ('euclidean', 'l2', 'minkowski').
        alpha: Distance scaling parameter.
        cluster_selection_method: Cluster extraction method ('eom' or 'leaf').
        allow_single_cluster: Allow a single cluster result.
        prediction_data: Cache data for approximate_predict on new points.
    """

    def __init__(
        self,
        min_cluster_size: int = 5,
        min_samples: Optional[int] = None,
        cluster_selection_epsilon: float = 0.0,
        max_cluster_size: int = 0,
        metric: str = "euclidean",
        alpha: float = 1.0,
        cluster_selection_method: str = "eom",
        allow_single_cluster: bool = False,
        prediction_data: bool = False,
    ) -> None:
        super().__init__(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=cluster_selection_epsilon,
            max_cluster_size=max_cluster_size,
            metric=metric,
            alpha=alpha,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
            prediction_data=prediction_data,
        )
        self.probabilities_: Optional[np.ndarray] = None

    def _create_model(self) -> Any:
        """Instantiate the cuML HDBSCAN estimator."""
        try:
            from cuml.cluster import HDBSCAN

            logger.info("Using cuML HDBSCAN (GPU)")
        except ImportError:
            try:
                from hdbscan import HDBSCAN

                logger.warning(
                    "cuML not available, falling back to hdbscan package (CPU)"
                )
                params = {
                    k: v
                    for k, v in self.params.items()
                    if k not in ("max_cluster_size", "prediction_data")
                }
                return HDBSCAN(**params)
            except ImportError:
                raise ImportError(
                    "Neither cuml.cluster.HDBSCAN nor hdbscan package is available. "
                    "Install cuml-cu12 or hdbscan."
                )

        return HDBSCAN(**self.params)

    def fit(self, X: np.ndarray) -> "HDBSCANClusterer":
        """Fit HDBSCAN to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            self
        """
        self.model = self._create_model()
        logger.info(
            "Fitting HDBSCAN with min_cluster_size=%d on %d samples",
            self.params["min_cluster_size"],
            X.shape[0],
        )
        self.model.fit(X)

        labels = self.model.labels_
        if hasattr(labels, "to_numpy"):
            labels = labels.to_numpy()
        elif hasattr(labels, "get"):
            labels = labels.get()
        self.labels_ = np.asarray(labels, dtype=np.int32)

        probs = getattr(self.model, "probabilities_", None)
        if probs is not None:
            if hasattr(probs, "to_numpy"):
                probs = probs.to_numpy()
            elif hasattr(probs, "get"):
                probs = probs.get()
            self.probabilities_ = np.asarray(probs, dtype=np.float32)

        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = int(np.sum(self.labels_ == -1))
        logger.info(
            "HDBSCAN found %d clusters and %d noise points", n_clusters, n_noise
        )
        return self

    def get_results(self) -> Dict[str, Any]:
        """Return HDBSCAN-specific results.

        Returns:
            Dictionary with n_clusters, n_noise, probabilities info,
            cluster persistence, and labels.
        """
        if self.model is None:
            return {}

        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = int(np.sum(self.labels_ == -1))

        persistence = getattr(self.model, "cluster_persistence_", None)
        if persistence is not None:
            if hasattr(persistence, "to_numpy"):
                persistence = persistence.to_numpy()
            elif hasattr(persistence, "get"):
                persistence = persistence.get()
            persistence = list(np.asarray(persistence))

        return {
            "algorithm": "HDBSCAN",
            "min_cluster_size": self.params["min_cluster_size"],
            "cluster_selection_method": self.params["cluster_selection_method"],
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "cluster_persistence": persistence,
            "has_probabilities": self.probabilities_ is not None,
            "labels": self.labels_,
        }
