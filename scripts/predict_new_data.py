#!/usr/bin/env python3
"""
Predict cluster labels for new data using a fitted KMeans model.

Demonstrates the predict workflow: fit on training data, then assign
labels to new unseen data points.

Note: Only KMeans supports predict() on new data. DBSCAN and HDBSCAN
      require fit_predict() on the full dataset.

Usage:
    python scripts/predict_new_data.py
    python scripts/predict_new_data.py --n-clusters 5
    python scripts/predict_new_data.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.loader import load_data
from src.data.preprocessing import scale_features
from src.clustering.kmeans import KMeansClusterer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--n-clusters", type=int, default=5, help="Number of clusters")
    parser.add_argument("--n-train", type=int, default=10_000, help="Training samples")
    parser.add_argument("--n-predict", type=int, default=1_000, help="Prediction samples")
    parser.add_argument("--n-features", type=int, default=10, help="Number of features")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("KMeans Prediction on New Data")
    logger.info("=" * 60)

    # Generate training data
    X_train, _ = load_data(
        source="synthetic",
        n_samples=args.n_train,
        n_features=args.n_features,
        random_state=42,
    )
    X_train = scale_features(X_train)

    # Generate new data to predict
    X_new, _ = load_data(
        source="synthetic",
        n_samples=args.n_predict,
        n_features=args.n_features,
        random_state=123,
    )
    X_new = scale_features(X_new)

    # Fit KMeans on training data
    clusterer = KMeansClusterer(n_clusters=args.n_clusters, random_state=42)
    clusterer.fit(X_train)
    logger.info("Training labels distribution:")
    train_labels = clusterer.labels_
    for c in range(args.n_clusters):
        count = int(np.sum(train_labels == c))
        logger.info("  Cluster %d: %d samples", c, count)

    # Predict labels for new data
    new_labels = clusterer.predict(X_new)
    logger.info("Prediction labels distribution:")
    for c in range(args.n_clusters):
        count = int(np.sum(new_labels == c))
        logger.info("  Cluster %d: %d samples", c, count)

    logger.info("Prediction complete: %d new samples assigned to %d clusters",
                len(new_labels), args.n_clusters)


if __name__ == "__main__":
    main()
