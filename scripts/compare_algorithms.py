#!/usr/bin/env python3
"""
Compare KMeans, DBSCAN, and HDBSCAN on the same dataset.

Runs all three clustering algorithms and produces a side-by-side
comparison of results and metrics.

Usage:
    python scripts/compare_algorithms.py
    python scripts/compare_algorithms.py --n-samples 50000
    python scripts/compare_algorithms.py --data path/to/data.csv
    python scripts/compare_algorithms.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.loader import load_data
from src.data.preprocessing import scale_features
from src.clustering.factory import create_clusterer
from src.evaluation.metrics import evaluate_clustering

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
    parser.add_argument("--data", type=str, default="synthetic", help="Data source")
    parser.add_argument("--n-samples", type=int, default=10_000, help="Samples for synthetic data")
    parser.add_argument("--n-features", type=int, default=10, help="Features for synthetic data")
    parser.add_argument("--no-scale", action="store_true", help="Disable feature scaling")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Algorithm Comparison: KMeans vs DBSCAN vs HDBSCAN")
    logger.info("=" * 60)

    # Load data
    X, ground_truth = load_data(
        source=args.data,
        n_samples=args.n_samples,
        n_features=args.n_features,
    )
    if not args.no_scale:
        X = scale_features(X)

    logger.info("Data: %d samples, %d features", X.shape[0], X.shape[1])

    # Define algorithms to compare
    algorithms = {
        "KMeans": {"n_clusters": 8, "random_state": 42},
        "DBSCAN": {"eps": 0.5, "min_samples": 5},
        "HDBSCAN": {"min_cluster_size": 15},
    }

    comparison = {}

    for algo_name, params in algorithms.items():
        logger.info("-" * 40)
        logger.info("Running %s", algo_name)
        logger.info("-" * 40)

        clusterer = create_clusterer(algo_name, params)

        t_start = time.perf_counter()
        clusterer.fit(X)
        elapsed = time.perf_counter() - t_start

        metrics = evaluate_clustering(
            X=X,
            labels=clusterer.labels_,
            ground_truth=ground_truth,
            compute_silhouette=True,
            model_results=clusterer.get_results(),
        )
        metrics["fit_time_seconds"] = round(elapsed, 4)

        comparison[algo_name] = metrics

    # Print comparison table
    logger.info("")
    logger.info("=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info("")

    header = f"{'Metric':<30}"
    for algo_name in algorithms:
        header += f" {algo_name:>12}"
    logger.info(header)
    logger.info("-" * (30 + 13 * len(algorithms)))

    common_keys = ["n_clusters", "n_noise_points", "n_samples", "fit_time_seconds"]
    optional_keys = ["silhouette_score", "adjusted_rand_score", "inertia"]

    for key in common_keys + optional_keys:
        row = f"{key:<30}"
        for algo_name in algorithms:
            val = comparison[algo_name].get(key, "N/A")
            if isinstance(val, float):
                row += f" {val:>12.4f}"
            else:
                row += f" {str(val):>12}"
        logger.info(row)

    logger.info("")
    logger.info("Comparison complete!")


if __name__ == "__main__":
    main()
