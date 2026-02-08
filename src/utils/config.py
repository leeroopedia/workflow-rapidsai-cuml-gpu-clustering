"""
Configuration loading and merging utilities.

Loads YAML configuration files and supports CLI argument overrides.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If config file does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    logger.info("Loading configuration from %s", path)
    with open(path) as f:
        config = yaml.safe_load(f)

    return config


def get_algorithm_params(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract algorithm-specific parameters from the config.

    Args:
        config: Full configuration dictionary.

    Returns:
        Dictionary of parameters for the selected algorithm.
    """
    algorithm = config.get("algorithm", "kmeans").lower()
    return dict(config.get(algorithm, {}))
