"""
Base class for clustering algorithm wrappers.

Provides a uniform interface for fitting, predicting, and inspecting
results across KMeans, DBSCAN, and HDBSCAN.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


class BaseClusterer(ABC):
    """Abstract base class for GPU clustering algorithms.

    Subclasses wrap a cuML estimator and expose a consistent interface
    for the clustering workflow pipeline.
    """

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.model: Any = None
        self.labels_: Optional[np.ndarray] = None

    @abstractmethod
    def fit(self, X: np.ndarray) -> "BaseClusterer":
        """Fit the clustering model to data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            self
        """

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit the model and return cluster labels.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of cluster labels, shape (n_samples,).
        """
        self.fit(X)
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data.

        Not all algorithms support prediction on unseen data.
        DBSCAN and HDBSCAN require fit_predict instead.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Array of cluster labels.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support predict() on new data. "
            "Use fit_predict() instead."
        )

    @abstractmethod
    def get_results(self) -> Dict[str, Any]:
        """Return a dictionary of fitted attributes and metadata.

        Returns:
            Dictionary with algorithm-specific results.
        """

    @property
    def name(self) -> str:
        """Human-readable name of the clustering algorithm."""
        return self.__class__.__name__
