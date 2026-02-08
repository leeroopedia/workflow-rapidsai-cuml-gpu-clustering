"""
Factory function for creating clusterer instances from configuration.
"""

import logging
from typing import Any, Dict

from src.clustering.base import BaseClusterer
from src.clustering.kmeans import KMeansClusterer
from src.clustering.dbscan import DBSCANClusterer
from src.clustering.hdbscan import HDBSCANClusterer

logger = logging.getLogger(__name__)

_ALGORITHMS = {
    "kmeans": KMeansClusterer,
    "dbscan": DBSCANClusterer,
    "hdbscan": HDBSCANClusterer,
}


def create_clusterer(algorithm: str, params: Dict[str, Any]) -> BaseClusterer:
    """Create a clustering algorithm instance from a name and parameters.

    Args:
        algorithm: One of 'kmeans', 'dbscan', or 'hdbscan'.
        params: Algorithm-specific hyperparameters.

    Returns:
        Configured BaseClusterer subclass instance.

    Raises:
        ValueError: If algorithm name is not recognized.
    """
    algo_key = algorithm.lower().strip()
    if algo_key not in _ALGORITHMS:
        raise ValueError(
            f"Unknown algorithm '{algorithm}'. "
            f"Choose from: {', '.join(_ALGORITHMS)}"
        )

    # Filter out None values so defaults are used
    clean_params = {k: v for k, v in params.items() if v is not None}

    cls = _ALGORITHMS[algo_key]
    logger.info("Creating %s with params: %s", cls.__name__, clean_params)
    return cls(**clean_params)
