"""
I/O utilities for saving clustering results.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


def save_labels(labels: np.ndarray, output_dir: str, filename: str = "labels.csv") -> Path:
    """Save cluster labels to a CSV file.

    Args:
        labels: Array of cluster labels.
        output_dir: Directory to write the file.
        filename: Name of the output file.

    Returns:
        Path to the saved file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    filepath = out_path / filename

    np.savetxt(filepath, labels, fmt="%d", header="cluster_label", comments="")
    logger.info("Saved cluster labels to %s", filepath)
    return filepath


def save_metrics(metrics: Dict[str, Any], output_dir: str, filename: str = "metrics.json") -> Path:
    """Save evaluation metrics to a JSON file.

    Args:
        metrics: Dictionary of metric names to values.
        output_dir: Directory to write the file.
        filename: Name of the output file.

    Returns:
        Path to the saved file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    filepath = out_path / filename

    # Convert numpy types to native Python for JSON serialization
    serializable = _make_serializable(metrics)

    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info("Saved evaluation metrics to %s", filepath)
    return filepath


def _make_serializable(obj: Any) -> Any:
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
