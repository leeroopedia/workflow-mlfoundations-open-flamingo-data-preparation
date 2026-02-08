"""
LAION WebDataset shard validator.

Verifies that LAION shards are properly formatted for the OpenFlamingo training
pipeline: each sample must contain both an image file (jpg/png/jpeg) and a text
file (txt) with the caption.

Reference: open_flamingo/train/data.py (filter_no_caption_or_no_image)
"""

import logging
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import braceexpand

logger = logging.getLogger(__name__)


@dataclass
class ShardStats:
    """Statistics for a single shard."""

    shard_path: str = ""
    total_samples: int = 0
    valid_samples: int = 0
    missing_caption: int = 0
    missing_image: int = 0
    errors: List[str] = field(default_factory=list)

    @property
    def invalid_samples(self) -> int:
        return self.total_samples - self.valid_samples


@dataclass
class ValidationReport:
    """Aggregated validation report across all shards."""

    shard_stats: List[ShardStats] = field(default_factory=list)

    @property
    def total_shards(self) -> int:
        return len(self.shard_stats)

    @property
    def total_samples(self) -> int:
        return sum(s.total_samples for s in self.shard_stats)

    @property
    def total_valid(self) -> int:
        return sum(s.valid_samples for s in self.shard_stats)

    @property
    def total_invalid(self) -> int:
        return self.total_samples - self.total_valid

    @property
    def error_shards(self) -> int:
        return sum(1 for s in self.shard_stats if s.errors)


def filter_no_caption_or_no_image(sample: dict) -> bool:
    """Check if a WebDataset sample has both a caption and an image.

    This is the same filter used in the OpenFlamingo training pipeline.

    Args:
        sample: A WebDataset sample dictionary with file extension keys.

    Returns:
        True if the sample has both a text caption and an image file.
    """
    has_text = "txt" in sample
    has_image = "png" in sample or "jpg" in sample or "jpeg" in sample
    return has_text and has_image


class LaionShardValidator:
    """Validates LAION WebDataset tar shards for training pipeline compatibility.

    Args:
        shard_pattern: Brace-expandable glob pattern for tar shard files.
        max_shards: Maximum number of shards to validate (0 = all).
        verbose: Whether to log per-shard statistics.
    """

    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
    TEXT_EXTENSION = ".txt"

    def __init__(
        self,
        shard_pattern: str,
        max_shards: int = 0,
        verbose: bool = True,
    ) -> None:
        self.shard_pattern = shard_pattern
        self.max_shards = max_shards
        self.verbose = verbose

    def validate(self) -> ValidationReport:
        """Run validation across all matching shards.

        Returns:
            A ValidationReport with per-shard and aggregate statistics.
        """
        shard_paths = list(braceexpand.braceexpand(self.shard_pattern))
        if self.max_shards > 0:
            shard_paths = shard_paths[: self.max_shards]

        logger.info("Validating %d LAION shard(s)...", len(shard_paths))
        report = ValidationReport()

        for shard_path in shard_paths:
            stats = self._validate_shard(shard_path)
            report.shard_stats.append(stats)

            if self.verbose:
                logger.info(
                    "  %s: %d/%d valid samples",
                    shard_path,
                    stats.valid_samples,
                    stats.total_samples,
                )

        logger.info(
            "Validation complete: %d/%d samples valid across %d shards "
            "(%d shards with errors)",
            report.total_valid,
            report.total_samples,
            report.total_shards,
            report.error_shards,
        )
        return report

    def _validate_shard(self, shard_path: str) -> ShardStats:
        """Validate a single tar shard file.

        Reads the tar archive and groups files by sample key (the part of the
        filename before the extension). Each sample is checked for the presence
        of both an image and a text file.

        Args:
            shard_path: Path to the tar file.

        Returns:
            ShardStats for this shard.
        """
        stats = ShardStats(shard_path=shard_path)

        try:
            with tarfile.open(shard_path, "r") as tar:
                # Group members by sample key
                samples: Dict[str, set] = defaultdict(set)
                for member in tar.getmembers():
                    if member.isfile():
                        name = Path(member.name)
                        key = name.stem
                        ext = name.suffix.lower()
                        samples[key].add(ext)

                stats.total_samples = len(samples)
                for key, extensions in samples.items():
                    has_image = bool(extensions & self.IMAGE_EXTENSIONS)
                    has_caption = self.TEXT_EXTENSION in extensions

                    if has_image and has_caption:
                        stats.valid_samples += 1
                    else:
                        if not has_caption:
                            stats.missing_caption += 1
                        if not has_image:
                            stats.missing_image += 1
        except (tarfile.TarError, OSError) as e:
            stats.errors.append(str(e))
            logger.error("Error reading shard %s: %s", shard_path, e)

        return stats
