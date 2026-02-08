"""
Clustering evaluation metrics.

Computes standard clustering quality metrics using cuML (GPU) when
available, with scikit-learn as a CPU fallback.

Supported metrics:
    - Silhouette Score: measures how similar a point is to its own cluster
      compared to other clusters. Range [-1, 1], higher is better.
    - Adjusted Rand Index (ARI): measures agreement between predicted and
      ground-truth labels. Range [-1, 1], 1.0 is perfect agreement.
    - Inertia: sum of squared distances to nearest cluster center (KMeans).
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    compute_silhouette: bool = True,
    model_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate clustering quality with multiple metrics.

    Args:
        X: Feature matrix of shape (n_samples, n_features).
        labels: Predicted cluster labels, shape (n_samples,).
        ground_truth: True labels for supervised metrics. None to skip.
        compute_silhouette: Whether to compute silhouette score.
        model_results: Optional dict from clusterer.get_results() for
            algorithm-specific metrics like inertia.

    Returns:
        Dictionary of metric names to values.
    """
    metrics: Dict[str, Any] = {}
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = int(np.sum(labels == -1))

    metrics["n_clusters"] = n_clusters
    metrics["n_noise_points"] = n_noise
    metrics["n_samples"] = len(labels)

    # Inertia from model results (KMeans only)
    if model_results and "inertia" in model_results:
        metrics["inertia"] = model_results["inertia"]

    # Silhouette score requires at least 2 clusters and no all-noise
    if compute_silhouette and n_clusters >= 2:
        metrics["silhouette_score"] = _compute_silhouette(X, labels)

    # Adjusted Rand Index if ground truth is available
    if ground_truth is not None:
        metrics["adjusted_rand_score"] = _compute_ari(ground_truth, labels)

    # Label distribution
    label_counts = {}
    for label_id in sorted(unique_labels):
        count = int(np.sum(labels == label_id))
        key = f"cluster_{label_id}" if label_id >= 0 else "noise"
        label_counts[key] = count
    metrics["label_distribution"] = label_counts

    return metrics


def _compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute silhouette score using GPU or CPU."""
    try:
        from cuml.metrics.cluster import silhouette_score

        score = float(silhouette_score(X, labels, metric="euclidean"))
        logger.info("Silhouette score (cuML GPU): %.4f", score)
    except ImportError:
        from sklearn.metrics import silhouette_score

        score = float(silhouette_score(X, labels, metric="euclidean"))
        logger.info("Silhouette score (sklearn CPU): %.4f", score)
    return score


def _compute_ari(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Compute Adjusted Rand Index using GPU or CPU."""
    try:
        from cuml.metrics.cluster import adjusted_rand_score

        score = float(adjusted_rand_score(labels_true, labels_pred))
        logger.info("Adjusted Rand Index (cuML GPU): %.4f", score)
    except ImportError:
        from sklearn.metrics import adjusted_rand_score

        score = float(adjusted_rand_score(labels_true, labels_pred))
        logger.info("Adjusted Rand Index (sklearn CPU): %.4f", score)
    return score
