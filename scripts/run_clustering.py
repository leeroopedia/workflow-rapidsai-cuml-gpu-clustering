#!/usr/bin/env python3
"""
GPU-accelerated clustering workflow.

End-to-end pipeline: load data, configure algorithm, fit model,
evaluate results, and save outputs.

Usage:
    python scripts/run_clustering.py
    python scripts/run_clustering.py --config config/default.yaml
    python scripts/run_clustering.py --algorithm dbscan --dbscan-eps 0.3
    python scripts/run_clustering.py --algorithm hdbscan --data path/to/data.csv
    python scripts/run_clustering.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.loader import load_data
from src.data.preprocessing import scale_features
from src.clustering.factory import create_clusterer
from src.evaluation.metrics import evaluate_clustering
from src.utils.config import load_config, get_algorithm_params
from src.utils.io import save_labels, save_metrics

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

    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["kmeans", "dbscan", "hdbscan"],
        help="Clustering algorithm (overrides config file)",
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to CSV data file, or 'synthetic' (overrides config file)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        help="Number of samples for synthetic data (overrides config file)",
    )
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable feature scaling",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Output directory for results (overrides config file)",
    )

    # KMeans overrides
    parser.add_argument("--kmeans-n-clusters", type=int, help="KMeans: number of clusters")
    parser.add_argument("--kmeans-max-iter", type=int, help="KMeans: max iterations")

    # DBSCAN overrides
    parser.add_argument("--dbscan-eps", type=float, help="DBSCAN: neighborhood radius")
    parser.add_argument("--dbscan-min-samples", type=int, help="DBSCAN: min samples for core point")

    # HDBSCAN overrides
    parser.add_argument("--hdbscan-min-cluster-size", type=int, help="HDBSCAN: min cluster size")

    return parser.parse_args()


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI argument overrides to the loaded configuration."""
    if args.algorithm:
        config["algorithm"] = args.algorithm
    if args.data:
        config.setdefault("data", {})["source"] = args.data
    if args.n_samples:
        config.setdefault("data", {})["n_samples"] = args.n_samples
    if args.no_scale:
        config.setdefault("data", {})["scale"] = False
    if args.output_dir:
        config.setdefault("output", {})["dir"] = args.output_dir

    # Algorithm-specific overrides
    if args.kmeans_n_clusters:
        config.setdefault("kmeans", {})["n_clusters"] = args.kmeans_n_clusters
    if args.kmeans_max_iter:
        config.setdefault("kmeans", {})["max_iter"] = args.kmeans_max_iter
    if args.dbscan_eps:
        config.setdefault("dbscan", {})["eps"] = args.dbscan_eps
    if args.dbscan_min_samples:
        config.setdefault("dbscan", {})["min_samples"] = args.dbscan_min_samples
    if args.hdbscan_min_cluster_size:
        config.setdefault("hdbscan", {})["min_cluster_size"] = args.hdbscan_min_cluster_size

    return config


def main() -> None:
    args = parse_args()

    # --- Load configuration ---
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        logger.warning("Config file %s not found, using defaults", config_path)
        config = {}

    config = apply_cli_overrides(config, args)

    data_cfg = config.get("data", {})
    eval_cfg = config.get("evaluation", {})
    output_cfg = config.get("output", {})
    algorithm = config.get("algorithm", "kmeans")

    logger.info("=" * 60)
    logger.info("GPU Clustering Workflow")
    logger.info("Algorithm: %s", algorithm.upper())
    logger.info("=" * 60)

    # --- Step 1: Data Preparation ---
    logger.info("Step 1/5: Data Preparation")
    X, ground_truth = load_data(
        source=data_cfg.get("source", "synthetic"),
        n_samples=data_cfg.get("n_samples", 10_000),
        n_features=data_cfg.get("n_features", 20),
        random_state=data_cfg.get("random_state", 42),
    )
    logger.info("Data shape: %s, dtype: %s", X.shape, X.dtype)

    if data_cfg.get("scale", True):
        X = scale_features(X)

    # --- Step 2: Algorithm Selection and Configuration ---
    logger.info("Step 2/5: Algorithm Selection and Configuration")
    algo_params = get_algorithm_params(config)
    clusterer = create_clusterer(algorithm, algo_params)

    # --- Step 3: Model Fitting ---
    logger.info("Step 3/5: Model Fitting")
    t_start = time.perf_counter()
    clusterer.fit(X)
    t_elapsed = time.perf_counter() - t_start
    logger.info("Fitting completed in %.3f seconds", t_elapsed)

    # --- Step 4: Label Assignment ---
    logger.info("Step 4/5: Label Assignment")
    labels = clusterer.labels_
    results = clusterer.get_results()
    logger.info("Cluster assignments complete: %d unique labels", len(set(labels)))

    # --- Step 5: Result Evaluation ---
    logger.info("Step 5/5: Result Evaluation")
    metrics = evaluate_clustering(
        X=X,
        labels=labels,
        ground_truth=ground_truth,
        compute_silhouette=eval_cfg.get("silhouette", True),
        model_results=results,
    )
    metrics["fit_time_seconds"] = round(t_elapsed, 4)
    metrics["algorithm"] = algorithm

    # --- Print summary ---
    logger.info("-" * 60)
    logger.info("Results Summary")
    logger.info("-" * 60)
    for key, value in metrics.items():
        if key != "label_distribution":
            logger.info("  %-25s: %s", key, value)
    if "label_distribution" in metrics:
        logger.info("  Label distribution:")
        for label, count in metrics["label_distribution"].items():
            logger.info("    %-23s: %d", label, count)

    # --- Save outputs ---
    output_dir = output_cfg.get("dir", "outputs")
    if output_cfg.get("save_labels", True):
        save_labels(labels, output_dir)
    if output_cfg.get("save_metrics", True):
        save_metrics(metrics, output_dir)

    logger.info("=" * 60)
    logger.info("Workflow completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
