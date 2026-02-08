"""
Utility functions for WebDataset initialization.

Provides shared epoch tracking, dataset size estimation, error-tolerant
tar parsing, and deterministic shard shuffling for distributed training.

Reference: open_flamingo/train/data_utils.py
"""

import ast
import json
import logging
import os
import random
import sys
from dataclasses import dataclass, field
from multiprocessing import Value
from typing import Optional

import braceexpand
import numpy as np
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import (
    base_plus_ext,
    tar_file_expander,
    url_opener,
    valid_sample,
)

logger = logging.getLogger(__name__)


class SharedEpoch:
    """Thread-safe shared epoch counter for synchronizing epoch across workers.

    Uses multiprocessing.Value for safe cross-process access.

    Args:
        epoch: Initial epoch number.
    """

    def __init__(self, epoch: int = 0) -> None:
        self.shared_epoch = Value("i", epoch)

    def set_value(self, epoch: int) -> None:
        self.shared_epoch.value = epoch

    def get_value(self) -> int:
        return self.shared_epoch.value


@dataclass
class DataInfo:
    """Container for a WebDataset dataloader and its associated metadata.

    Attributes:
        dataloader: The WebLoader or DataLoader instance.
        sampler: Optional distributed sampler.
        shared_epoch: Optional shared epoch counter for deterministic shuffling.
    """

    dataloader: DataLoader
    sampler: Optional[DistributedSampler] = None
    shared_epoch: Optional[SharedEpoch] = None

    def set_epoch(self, epoch: int) -> None:
        """Update the epoch for both shared_epoch and sampler."""
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def get_dataset_size(shards: str) -> tuple:
    """Estimate the total number of samples and shards for a WebDataset.

    Looks for sizes.json or __len__ files in the shard directory. Falls back
    to None if no size information is available.

    Args:
        shards: Brace-expandable shard path pattern.

    Returns:
        Tuple of (total_size, num_shards). total_size may be None.
    """
    shards_list = list(braceexpand.braceexpand(shards))
    dir_path = os.path.dirname(shards_list[0]) if shards_list else ""
    sizes_filename = os.path.join(dir_path, "sizes.json")
    len_filename = os.path.join(dir_path, "__len__")

    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, "r"))
        total_size = sum(
            int(sizes[os.path.basename(shard)])
            if os.path.basename(shard) in sizes
            else 0
            for shard in shards_list
        )
    elif os.path.exists(len_filename):
        total_size = ast.literal_eval(open(len_filename, "r").read())
    else:
        total_size = None

    num_shards = len(shards_list)
    return total_size, num_shards


def filter_no_caption_or_no_image(sample: dict) -> bool:
    """Filter out WebDataset samples missing a caption or image.

    Used as a wds.select() filter in the LAION data pipeline.

    Args:
        sample: WebDataset sample dict with file extension keys.

    Returns:
        True if sample has both a text file and an image file.
    """
    return ("txt" in sample) and (
        "png" in sample or "jpg" in sample or "jpeg" in sample
    )


def log_and_continue(exn: Exception) -> bool:
    """WebDataset error handler that logs and continues.

    Args:
        exn: The exception that was raised.

    Returns:
        True (always continues).
    """
    logging.warning("Handling webdataset error (%s). Ignoring.", repr(exn))
    return True


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Group tar file entries by sample key without throwing on duplicates.

    This is a re-implementation of the webdataset grouping function that
    handles duplicate suffixes gracefully (which can happen in LAION-400M
    when a tar ends with the same prefix as the next begins).

    Args:
        data: Iterator of file entries from tar_file_expander.
        keys: Function to split filename into (key, extension).
        lcase: Whether to lowercase extensions.
        suffixes: Optional set of allowed suffixes.
        handler: Error handler callable.

    Yields:
        Sample dicts with __key__ and file extension keys.
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        if (
            current_sample is None
            or prefix != current_sample["__key__"]
            or suffix in current_sample
        ):
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    """Extract samples from tar files without throwing on errors.

    A re-implementation of webdataset's tarfile_to_samples that uses
    group_by_keys_nothrow for error tolerance.

    Args:
        src: Source iterator of shard URLs.
        handler: Error handler callable.

    Returns:
        Iterator of sample dicts.
    """
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed(increment: int = 0) -> int:
    """Get a deterministic seed for the current dataloader worker.

    Args:
        increment: Optional increment to space out seeds across iterations.

    Returns:
        Worker-specific seed value.
    """
    worker_info = get_worker_info()
    if worker_info is not None:
        seed = worker_info.seed
        if increment:
            seed += increment * max(1, worker_info.num_workers)
        return seed
    return wds.utils.pytorch_worker_seed()


class detshuffle2(wds.PipelineStage):
    """Deterministic shuffle pipeline stage for WebDataset.

    Produces the same shuffle order given the same seed and epoch,
    which is important for reproducibility across distributed workers.

    Args:
        bufsize: Shuffle buffer size.
        initial: Number of items to prefetch before shuffling.
        seed: Base random seed.
        epoch: Epoch counter (int or SharedEpoch).
    """

    def __init__(
        self,
        bufsize: int = 1000,
        initial: int = 100,
        seed: int = 0,
        epoch: int = -1,
    ) -> None:
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            seed = pytorch_worker_seed(epoch)
        else:
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """Shard resampling dataset for infinite iteration.

    Yields shard URLs sampled with replacement, enabling continuous
    training without explicit epoch boundaries.

    Args:
        urls: Brace-expandable shard URL pattern or list.
        nshards: Maximum number of shards to yield per epoch.
        worker_seed: Optional callable returning a worker-specific seed.
        deterministic: Whether to reset the RNG each epoch.
        epoch: Epoch counter (int or SharedEpoch).
    """

    def __init__(
        self,
        urls,
        nshards: int = sys.maxsize,
        worker_seed=None,
        deterministic: bool = False,
        epoch: int = -1,
    ) -> None:
        super().__init__()
        urls = wds.shardlists.expand_urls(urls)
        self.urls = urls
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            self.epoch += 1
            epoch = self.epoch

        if self.deterministic:
            if self.worker_seed is None:
                seed = pytorch_worker_seed(epoch)
            else:
                seed = self.worker_seed() + epoch
            self.rng.seed(seed)

        for _ in range(self.nshards):
            yield dict(url=self.rng.choice(self.urls))
