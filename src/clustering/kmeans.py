"""
GPU-accelerated KMeans clustering using cuML.

KMeans partitions data into k clusters by minimizing within-cluster
sum of squared distances (inertia). It is the right choice when the
number of clusters is known a priori.

cuML API reference:
    cuml.cluster.KMeans(n_clusters=8, max_iter=300, tol=1e-4,
                        init='scalable-k-means++', n_init='auto',
                        oversampling_factor=2.0, max_samples_per_batch=32768)
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.clustering.base import BaseClusterer

logger = logging.getLogger(__name__)


class KMeansClusterer(BaseClusterer):
    """Wrapper around cuML KMeans with scikit-learn-compatible API.

    Args:
        n_clusters: Number of clusters to form.
        max_iter: Maximum number of EM iterations.
        tol: Convergence tolerance on inertia.
        init: Centroid initialization method. One of 'scalable-k-means++',
            'k-means||', 'k-means++', or 'random'.
        n_init: Number of random initializations. 'auto' selects based on init.
        oversampling_factor: Factor for scalable-k-means++ oversampling.
        max_samples_per_batch: Batch size for distance computation.
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        max_iter: int = 300,
        tol: float = 1e-4,
        init: str = "scalable-k-means++",
        n_init: str = "auto",
        oversampling_factor: float = 2.0,
        max_samples_per_batch: int = 32768,
        random_state: Optional[int] = 42,
    ) -> None:
        super().__init__(
            n_clusters=n_clusters,
            max_iter=max_iter,
            tol=tol,
            init=init,
            n_init=n_init,
            oversampling_factor=oversampling_factor,
            max_samples_per_batch=max_samples_per_batch,
            random_state=random_state,
        )

    def _create_model(self) -> Any:
        """Instantiate the cuML KMeans estimator."""
        try:
            from cuml.cluster import KMeans

            logger.info("Using cuML KMeans (GPU)")
        except ImportError:
            from sklearn.cluster import KMeans

            logger.warning("cuML not available, falling back to sklearn KMeans (CPU)")
            # sklearn doesn't support some cuML-specific params
            params = {
                k: v
                for k, v in self.params.items()
                if k
                not in ("oversampling_factor", "max_samples_per_batch")
            }
            if params.get("init") == "scalable-k-means++":
                params["init"] = "k-means++"
            if params.get("n_init") == "auto":
                params["n_init"] = 10
            return KMeans(**params)

        return KMeans(**self.params)

    def fit(self, X: np.ndarray) -> "KMeansClusterer":
        """Fit KMeans to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            self
        """
        self.model = self._create_model()
        logger.info(
            "Fitting KMeans with n_clusters=%d on %d samples, %d features",
            self.params["n_clusters"],
            X.shape[0],
            X.shape[1],
        )
        self.model.fit(X)

        # Convert labels to numpy for consistent downstream handling
        labels = self.model.labels_
        if hasattr(labels, "to_numpy"):
            labels = labels.to_numpy()
        elif hasattr(labels, "get"):
            labels = labels.get()
        self.labels_ = np.asarray(labels, dtype=np.int32)

        logger.info(
            "KMeans converged in %s iterations, inertia=%.4f",
            getattr(self.model, "n_iter_", "N/A"),
            getattr(self.model, "inertia_", float("nan")),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Assign new data points to nearest cluster centroids.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of cluster labels, shape (n_samples,).
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted. Call fit() first.")
        labels = self.model.predict(X)
        if hasattr(labels, "to_numpy"):
            labels = labels.to_numpy()
        elif hasattr(labels, "get"):
            labels = labels.get()
        return np.asarray(labels, dtype=np.int32)

    def get_results(self) -> Dict[str, Any]:
        """Return KMeans-specific results.

        Returns:
            Dictionary containing cluster_centers, inertia, n_iter, labels,
            and number of clusters found.
        """
        if self.model is None:
            return {}

        centers = self.model.cluster_centers_
        if hasattr(centers, "to_numpy"):
            centers = centers.to_numpy()
        elif hasattr(centers, "get"):
            centers = centers.get()

        return {
            "algorithm": "KMeans",
            "n_clusters": self.params["n_clusters"],
            "inertia": float(getattr(self.model, "inertia_", float("nan"))),
            "n_iter": int(getattr(self.model, "n_iter_", -1)),
            "cluster_centers_shape": np.asarray(centers).shape,
            "labels": self.labels_,
        }
