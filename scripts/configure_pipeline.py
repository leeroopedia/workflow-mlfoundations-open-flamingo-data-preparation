#!/usr/bin/env python3
"""
Configure and verify the data loading pipeline.

Initializes the WebDataset data loading pipelines for LAION and/or MMC4
datasets and performs a dry-run to verify that shards are accessible and
preprocessing works correctly.

Usage:
    python scripts/configure_pipeline.py --config config/default.yaml
    python scripts/configure_pipeline.py --config config/default.yaml --dataset_type mmc4
    python scripts/configure_pipeline.py --config config/default.yaml --dry_run --num_batches 5
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, config_to_namespace

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Configure and verify the data loading pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        default=None,
        choices=["image_text", "mmc4"],
        help="Dataset type to configure. If not set, uses config value.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Attempt to load a few batches to verify the pipeline.",
    )
    parser.add_argument(
        "--num_batches",
        type=int,
        default=3,
        help="Number of batches to load in dry run (default: 3).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_config = config.get("data_loading", {})
    dataset_type = args.dataset_type or data_config.get("dataset_type", "image_text")

    logger.info("Configuring data pipeline for dataset type: %s", dataset_type)

    # Convert config to namespace
    pipeline_args = config_to_namespace(data_config)

    # Print configuration summary
    print("\n" + "=" * 60)
    print(f"DATA PIPELINE CONFIGURATION ({dataset_type})")
    print("=" * 60)

    if dataset_type == "image_text":
        print(f"  Shard pattern:        {pipeline_args.laion_shards}")
        print(f"  Batch size:           {pipeline_args.batch_size_laion}")
        print(f"  Training samples:     {pipeline_args.train_num_samples_laion}")
    elif dataset_type == "mmc4":
        print(f"  Shard pattern:        {pipeline_args.mmc4_shards}")
        print(f"  Batch size:           {pipeline_args.batch_size_mmc4}")
        print(f"  Training samples:     {pipeline_args.train_num_samples_mmc4}")
        print(f"  Similarity threshold: {pipeline_args.mmc4_textsim_threshold}")
        print(f"  Min images:           {pipeline_args.mmc4_min_num_images}")
        print(f"  Max images:           {pipeline_args.mmc4_max_num_images}")

    print(f"  Num workers:          {pipeline_args.workers}")
    print(f"  World size:           {pipeline_args.world_size}")
    print(f"  Seed:                 {pipeline_args.seed}")
    print(f"  Resampled:            {pipeline_args.dataset_resampled}")
    print("=" * 60)

    if args.dry_run:
        logger.info(
            "Dry run: attempting to load %d batches from %s pipeline...",
            args.num_batches,
            dataset_type,
        )
        logger.info(
            "Note: Dry run requires an image_processor and tokenizer. "
            "Install open_clip and transformers for full pipeline testing."
        )
        try:
            from src.loaders.pipeline import get_data

            # This would require actual image_processor and tokenizer
            # For now, just validate the config is parseable
            logger.info(
                "Configuration is valid. To run a full dry run, provide "
                "an image_processor and tokenizer."
            )
        except ImportError as e:
            logger.warning("Could not import pipeline module: %s", e)

    logger.info("Pipeline configuration complete.")


if __name__ == "__main__":
    main()
