"""
Configuration loading utility.

Loads YAML configuration files and converts them to argparse-like
namespace objects compatible with the data loading pipeline.
"""

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def config_to_namespace(config: Dict[str, Any]) -> argparse.Namespace:
    """Convert a data_loading config dict to an argparse.Namespace.

    Maps the YAML config structure to the flat namespace expected by
    the data loading pipeline functions (get_laion_dataset, get_mmc4_dataset).

    Args:
        config: The 'data_loading' section of the YAML config.

    Returns:
        Namespace with attributes matching pipeline expectations.
    """
    laion = config.get("laion", {})
    mmc4 = config.get("mmc4", {})

    ns = argparse.Namespace(
        # LAION settings
        laion_shards=laion.get("shards"),
        batch_size_laion=laion.get("batch_size", 128),
        train_num_samples_laion=laion.get("train_num_samples", 1000000),
        # MMC4 settings
        mmc4_shards=mmc4.get("shards"),
        batch_size_mmc4=mmc4.get("batch_size", 128),
        train_num_samples_mmc4=mmc4.get("train_num_samples", 500000),
        mmc4_textsim_threshold=mmc4.get("textsim_threshold", 30.0),
        mmc4_min_num_images=mmc4.get("min_num_images", 1),
        mmc4_max_num_images=mmc4.get("max_num_images", 6),
        # General settings
        workers=config.get("num_workers", 4),
        world_size=1,
        seed=config.get("seed", 42),
        dataset_resampled=config.get("dataset_resampled", False),
    )
    return ns
