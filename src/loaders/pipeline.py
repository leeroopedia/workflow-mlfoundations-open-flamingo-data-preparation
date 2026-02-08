"""
WebDataset data loading pipelines for LAION and MMC4 datasets.

Builds streaming data pipelines using the webdataset library with
deterministic shard shuffling, distributed data splitting, image
preprocessing, and text tokenization.

Reference: open_flamingo/train/data.py (get_data, get_laion_dataset, get_mmc4_dataset)
"""

import functools
import math
import logging
from typing import Callable, Optional

import webdataset as wds

from src.preprocessing.image_preprocessing import preprocess_image
from src.preprocessing.text_preprocessing import (
    preprocess_interleaved,
    preprocess_laion_text,
)
from src.utils.data_utils import (
    DataInfo,
    SharedEpoch,
    ResampledShards2,
    detshuffle2,
    filter_no_caption_or_no_image,
    get_dataset_size,
    log_and_continue,
    tarfile_to_samples_nothrow,
)

logger = logging.getLogger(__name__)

# Shuffle buffer configuration
_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000


def get_data(
    args,
    image_processor: Callable,
    tokenizer,
    dataset_type: str,
    epoch: int = 0,
) -> DataInfo:
    """Get a WebDataset pipeline for the specified dataset type.

    This is the main entry point for creating data loaders. It dispatches
    to get_laion_dataset or get_mmc4_dataset based on dataset_type.

    Args:
        args: Configuration namespace with dataset paths and hyperparameters.
        image_processor: CLIP image processor callable.
        tokenizer: HuggingFace tokenizer with Flamingo special tokens.
        dataset_type: Either "image_text" (LAION) or "mmc4".
        epoch: Current training epoch for deterministic shuffling.

    Returns:
        DataInfo with a .dataloader (WebLoader) and .shared_epoch.

    Raises:
        ValueError: If dataset_type is not recognized.
    """
    if dataset_type == "image_text":
        return get_laion_dataset(args, image_processor, tokenizer, epoch)
    elif dataset_type == "mmc4":
        return get_mmc4_dataset(args, image_processor, tokenizer, epoch)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def get_laion_dataset(
    args,
    image_processor: Callable,
    tokenizer,
    epoch: int = 0,
    floor: bool = False,
) -> DataInfo:
    """Build a WebDataset pipeline for LAION image-text pairs.

    The pipeline:
    1. Lists/resamples shards
    2. Shuffles shards deterministically
    3. Splits by node and worker
    4. Extracts tar samples (error-tolerant)
    5. Shuffles samples
    6. Filters samples missing captions or images
    7. Decodes images as PIL RGB
    8. Extracts (image, text) tuples
    9. Batches samples
    10. Applies image preprocessing and text tokenization

    Args:
        args: Config with laion_shards, batch_size_laion, train_num_samples_laion,
            workers, world_size, seed, dataset_resampled.
        image_processor: CLIP image processor.
        tokenizer: Tokenizer with Flamingo special tokens.
        epoch: Current epoch.
        floor: If True, use floor for batch count rounding.

    Returns:
        DataInfo with configured WebLoader.
    """
    input_shards = args.laion_shards
    assert input_shards is not None, "laion_shards must be specified"
    resampled = getattr(args, "dataset_resampled", False)

    num_samples, num_shards = get_dataset_size(input_shards)
    num_samples = None
    if not num_samples:
        num_samples = args.train_num_samples_laion
        if not num_samples:
            raise RuntimeError(
                "Number of dataset samples must be specified for the training dataset. "
                "Please specify via --train_num_samples_laion."
            )

    shared_epoch = SharedEpoch(epoch=epoch)
    if resampled:
        pipeline = [
            ResampledShards2(input_shards, deterministic=True, epoch=shared_epoch)
        ]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    preprocess_image_fn = functools.partial(
        preprocess_image, image_processor=image_processor
    )
    preprocess_text_fn = functools.partial(preprocess_laion_text, tokenizer=tokenizer)

    if not resampled:
        pipeline.extend(
            [
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ]
        )

    pipeline.extend(
        [
            tarfile_to_samples_nothrow,
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
            wds.select(filter_no_caption_or_no_image),
            wds.decode("pilrgb", handler=log_and_continue),
            wds.to_tuple("jpg;png;jpeg", "txt", handler=log_and_continue),
            wds.batched(args.batch_size_laion, partial=False),
            wds.map_tuple(
                preprocess_image_fn, preprocess_text_fn, handler=log_and_continue
            ),
        ]
    )

    dataset = wds.DataPipeline(*pipeline)
    if not resampled:
        assert (
            num_shards >= args.workers * args.world_size
        ), "Number of shards must be >= total workers"

    round_fn = math.floor if floor else math.ceil
    global_batch_size = args.batch_size_laion * args.world_size
    num_batches = round_fn(num_samples / global_batch_size)
    num_workers = max(1, args.workers)
    num_worker_batches = round_fn(num_batches / num_workers)
    num_batches = num_worker_batches * num_workers
    num_samples = num_batches * global_batch_size
    dataset = dataset.with_epoch(num_worker_batches)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=True,
    )
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    logger.info(
        "LAION dataset: %d samples, %d batches, %d shards",
        num_samples,
        num_batches,
        num_shards,
    )
    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)


def get_mmc4_dataset(
    args,
    image_processor: Callable,
    tokenizer,
    epoch: int = 0,
    floor: bool = False,
) -> DataInfo:
    """Build a WebDataset pipeline for MMC4 interleaved image-text sequences.

    The pipeline:
    1. Lists/resamples shards
    2. Shuffles shards deterministically
    3. Splits by node and worker
    4. Extracts tar samples (error-tolerant)
    5. Shuffles samples
    6. Extracts JSON field
    7. Applies interleaved preprocessing (base64 decode, similarity filter, tokenize)
    8. Batches samples

    Args:
        args: Config with mmc4_shards, batch_size_mmc4, train_num_samples_mmc4,
            mmc4_textsim_threshold, mmc4_min_num_images, mmc4_max_num_images,
            workers, world_size, seed, dataset_resampled.
        image_processor: CLIP image processor.
        tokenizer: Tokenizer with Flamingo special tokens.
        epoch: Current epoch.
        floor: If True, use floor for batch count rounding.

    Returns:
        DataInfo with configured WebLoader.
    """
    input_shards = args.mmc4_shards
    assert input_shards is not None, "mmc4_shards must be specified"
    resampled = getattr(args, "dataset_resampled", False)

    num_samples, num_shards = get_dataset_size(input_shards)
    num_samples = None
    if not num_samples:
        num_samples = args.train_num_samples_mmc4
        if not num_samples:
            raise RuntimeError(
                "Number of dataset samples must be specified for the training dataset. "
                "Please specify via --train_num_samples_mmc4."
            )

    shared_epoch = SharedEpoch(epoch=epoch)
    if resampled:
        pipeline = [
            ResampledShards2(input_shards, deterministic=True, epoch=shared_epoch)
        ]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    preprocess_fn = functools.partial(
        preprocess_interleaved,
        clip_processor=image_processor,
        tokenizer=tokenizer,
        sim_threshold=args.mmc4_textsim_threshold,
        min_num_images=args.mmc4_min_num_images,
        max_num_images=args.mmc4_max_num_images,
    )

    if not resampled:
        pipeline.extend(
            [
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ]
        )

    pipeline.extend(
        [
            tarfile_to_samples_nothrow,
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
            wds.to_tuple("json", handler=log_and_continue),
            wds.map(preprocess_fn, handler=log_and_continue),
            wds.batched(args.batch_size_mmc4, partial=False),
        ]
    )

    dataset = wds.DataPipeline(*pipeline)
    if not resampled:
        assert (
            num_shards >= args.workers * args.world_size
        ), "Number of shards must be >= total workers"

    round_fn = math.floor if floor else math.ceil
    global_batch_size = args.batch_size_mmc4 * args.world_size
    num_batches = round_fn(num_samples / global_batch_size)
    num_workers = max(1, args.workers)
    num_worker_batches = round_fn(num_batches / num_workers)
    num_batches = num_worker_batches * num_workers
    num_samples = num_batches * global_batch_size
    dataset = dataset.with_epoch(num_worker_batches)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=True,
    )
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    logger.info(
        "MMC4 dataset: %d samples, %d batches, %d shards",
        num_samples,
        num_batches,
        num_shards,
    )
    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)
