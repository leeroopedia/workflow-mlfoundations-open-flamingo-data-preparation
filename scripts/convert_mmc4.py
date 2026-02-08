#!/usr/bin/env python3
"""
Convert MMC4 ZIP+JSON+images into WebDataset tar shards.

This script transforms MMC4 data (ZIP archives containing JSON documents
with image metadata, plus separately downloaded images) into WebDataset
tar files suitable for OpenFlamingo training.

Usage:
    python scripts/convert_mmc4.py \
        --output_dir /data/mmc4/wds_shards \
        --zip_files "/data/mmc4/raw/shard_{0..23098}.zip" \
        --image_dir /data/mmc4/images \
        --num_files_per_shard 1000

    python scripts/convert_mmc4.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.converters.mmc4_converter import MMC4Converter
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert MMC4 ZIP+JSON+images to WebDataset tar shards.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overridden by explicit arguments).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for output tar shards.",
    )
    parser.add_argument(
        "--zip_files",
        type=str,
        default=None,
        help="Brace-expandable glob for MMC4 ZIP archives "
        '(e.g., "path/shard_{0..23098}.zip").',
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory containing downloaded images organized by shard index.",
    )
    parser.add_argument(
        "--num_files_per_shard",
        type=int,
        default=None,
        help="Number of ZIP shards per output tar file (default: 1000).",
    )
    args = parser.parse_args()

    # Load from config if provided
    output_dir = args.output_dir
    zip_files = args.zip_files
    image_dir = args.image_dir
    num_files_per_shard = args.num_files_per_shard

    if args.config:
        config = load_config(args.config)
        mmc4_config = config.get("mmc4_conversion", {})
        output_dir = output_dir or mmc4_config.get("output_dir")
        zip_files = zip_files or mmc4_config.get("zip_files")
        image_dir = image_dir or mmc4_config.get("image_dir")
        num_files_per_shard = num_files_per_shard or mmc4_config.get(
            "num_files_per_shard", 1000
        )

    # Validate required arguments
    if not all([output_dir, zip_files, image_dir]):
        parser.error(
            "Required: --output_dir, --zip_files, and --image_dir "
            "(or provide via --config)."
        )

    num_files_per_shard = num_files_per_shard or 1000

    logger.info("Starting MMC4 to WebDataset conversion")
    logger.info("  ZIP files:  %s", zip_files)
    logger.info("  Image dir:  %s", image_dir)
    logger.info("  Output dir: %s", output_dir)
    logger.info("  Files/shard: %d", num_files_per_shard)

    converter = MMC4Converter(
        output_dir=output_dir,
        zip_files=zip_files,
        image_dir=image_dir,
        num_files_per_shard=num_files_per_shard,
    )
    converter.convert()

    logger.info("Conversion completed successfully!")


if __name__ == "__main__":
    main()
