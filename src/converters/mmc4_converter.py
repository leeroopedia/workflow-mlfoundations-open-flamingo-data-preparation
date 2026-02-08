"""
MMC4-to-WebDataset converter.

Transforms MMC4 ZIP archives (containing JSON documents with image metadata)
into WebDataset tar shards with base64-encoded images embedded in the JSON.

Reference: open_flamingo/scripts/convert_mmc4_to_wds.py
"""

import base64
import json
import logging
import os
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import braceexpand
import webdataset as wds
from PIL import Image

logger = logging.getLogger(__name__)


class MMC4Converter:
    """Converts MMC4 ZIP+JSON+images into WebDataset tar shards.

    Each MMC4 ZIP archive contains a JSON file where each line is a document
    with text_list and image_info fields. The converter loads the corresponding
    images from disk, encodes them as base64, and writes the combined data
    into WebDataset tar files.

    Args:
        output_dir: Directory for output tar shards.
        zip_files: Brace-expandable glob pattern for MMC4 ZIP archives.
        image_dir: Directory containing downloaded images organized by shard index.
        num_files_per_shard: Number of ZIP archives to process before rotating
            to a new output tar shard. Defaults to 1000.
    """

    def __init__(
        self,
        output_dir: str,
        zip_files: str,
        image_dir: str,
        num_files_per_shard: int = 1000,
    ) -> None:
        self.output_dir = output_dir
        self.zip_files = zip_files
        self.image_dir = image_dir
        self.num_files_per_shard = num_files_per_shard

    def convert(self) -> None:
        """Run the MMC4-to-WebDataset conversion.

        Iterates through each ZIP shard, extracts JSON documents, loads and
        base64-encodes the corresponding images, and writes the combined
        JSON into WebDataset tar files.
        """
        os.makedirs(self.output_dir, exist_ok=True)
        doc_shards = list(braceexpand.braceexpand(self.zip_files))
        logger.info("Found %d MMC4 ZIP shards to process", len(doc_shards))

        output_pattern = os.path.join(self.output_dir, "%09d.tar")
        total_samples = 0
        skipped_images = 0

        with wds.ShardWriter(output_pattern) as sink:
            for idx, shard_path in enumerate(doc_shards):
                logger.info(
                    "Processing shard %d/%d: %s",
                    idx + 1,
                    len(doc_shards),
                    shard_path,
                )
                samples_in_shard, skipped = self._process_zip_shard(
                    sink, shard_path, idx
                )
                total_samples += samples_in_shard
                skipped_images += skipped

                if (idx + 1) % self.num_files_per_shard == 0:
                    sink.next_stream()

        logger.info(
            "Conversion complete. Total samples: %d, Skipped images: %d",
            total_samples,
            skipped_images,
        )

    def _process_zip_shard(
        self,
        sink: wds.ShardWriter,
        shard_path: str,
        shard_idx: int,
    ) -> tuple:
        """Process a single MMC4 ZIP archive.

        Args:
            sink: WebDataset ShardWriter to write samples to.
            shard_path: Path to the ZIP archive.
            shard_idx: Index of the shard (used for image directory lookup).

        Returns:
            Tuple of (samples_written, images_skipped).
        """
        samples_written = 0
        images_skipped = 0

        try:
            with zipfile.ZipFile(shard_path, "r") as zip_file:
                json_filename = zip_file.namelist()[0]
                with zip_file.open(json_filename, "r") as json_file:
                    for line in json_file:
                        sample_data = json.loads(line)
                        image_info = sample_data["image_info"]
                        image_names = [img["image_name"] for img in image_info]

                        for img_idx, image_name in enumerate(image_names):
                            success = self._encode_image(
                                sample_data, img_idx, image_name, shard_idx
                            )
                            if not success:
                                images_skipped += 1

                        key_str = uuid.uuid4().hex
                        sink.write({"__key__": key_str, "json": sample_data})
                        samples_written += 1
        except (zipfile.BadZipFile, KeyError) as e:
            logger.error("Error processing shard %s: %s", shard_path, e)

        return samples_written, images_skipped

    def _encode_image(
        self,
        sample_data: dict,
        img_idx: int,
        image_name: str,
        shard_idx: int,
    ) -> bool:
        """Load an image from disk and encode it as base64 into the sample data.

        Args:
            sample_data: The JSON document to update with base64 image data.
            img_idx: Index of the image in the image_info list.
            image_name: Filename of the image.
            shard_idx: Shard index for directory lookup.

        Returns:
            True if the image was successfully encoded, False otherwise.
        """
        image_path = os.path.join(self.image_dir, str(shard_idx), image_name)
        try:
            img = Image.open(image_path).convert("RGB")
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            sample_data["image_info"][img_idx]["image_base64"] = img_str
            return True
        except FileNotFoundError:
            logger.warning(
                "Image not found: %s (may be a 404 during download)", image_path
            )
            return False
        except Exception as e:
            logger.warning("Error processing image %s: %s", image_path, e)
            return False
