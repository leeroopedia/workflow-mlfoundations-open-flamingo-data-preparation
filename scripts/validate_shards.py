#!/usr/bin/env python3
"""
Validate LAION WebDataset tar shards for OpenFlamingo training.

Checks that each sample in the tar shards contains both an image file
(jpg/png/jpeg) and a text file (txt) with the caption. Reports per-shard
and aggregate statistics.

Usage:
    python scripts/validate_shards.py \
        --shard_pattern "/data/laion/shard-{0000..0999}.tar" \
        --max_shards 10

    python scripts/validate_shards.py --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validators.laion_validator import LaionShardValidator
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate LAION WebDataset tar shards.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--shard_pattern",
        type=str,
        default=None,
        help="Brace-expandable glob for LAION tar shards "
        '(e.g., "path/shard-{0000..0999}.tar").',
    )
    parser.add_argument(
        "--max_shards",
        type=int,
        default=0,
        help="Maximum number of shards to validate (0 = all).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Log per-shard statistics.",
    )
    args = parser.parse_args()

    # Load from config if provided
    shard_pattern = args.shard_pattern
    max_shards = args.max_shards
    verbose = args.verbose

    if args.config:
        config = load_config(args.config)
        laion_config = config.get("laion_validation", {})
        shard_pattern = shard_pattern or laion_config.get("shard_pattern")
        max_shards = max_shards or laion_config.get("max_shards_to_check", 0)
        verbose = laion_config.get("verbose", True)

    if not shard_pattern:
        parser.error(
            "Required: --shard_pattern (or provide via --config)."
        )

    logger.info("Starting LAION shard validation")
    logger.info("  Shard pattern: %s", shard_pattern)
    logger.info("  Max shards:    %s", max_shards if max_shards > 0 else "all")

    validator = LaionShardValidator(
        shard_pattern=shard_pattern,
        max_shards=max_shards,
        verbose=verbose,
    )
    report = validator.validate()

    # Print summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"  Total shards checked:  {report.total_shards}")
    print(f"  Total samples:         {report.total_samples}")
    print(f"  Valid samples:         {report.total_valid}")
    print(f"  Invalid samples:       {report.total_invalid}")
    print(f"  Shards with errors:    {report.error_shards}")

    if report.total_samples > 0:
        pct = report.total_valid / report.total_samples * 100
        print(f"  Validity rate:         {pct:.1f}%")
    print("=" * 60)

    if report.total_invalid > 0:
        logger.warning(
            "%d invalid samples found. These will be filtered during training.",
            report.total_invalid,
        )


if __name__ == "__main__":
    main()
