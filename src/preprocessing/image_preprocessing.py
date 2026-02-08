"""
Image preprocessing for the OpenFlamingo training pipeline.

Handles converting PIL images to tensors, applying augmentations
(random horizontal flip), and batching.

Reference: open_flamingo/train/data.py (preprocess_image)
"""

from typing import Callable, List

import torch
import torchvision.transforms
from PIL import Image


def preprocess_image(
    images: List[Image.Image],
    image_processor: Callable,
) -> torch.Tensor:
    """Convert a list of PIL images to a batched tensor with augmentation.

    Applies the CLIP image processor to each image, concatenates them into
    a batch, and applies a random horizontal flip with probability 0.5.

    Args:
        images: List of PIL Image objects to preprocess.
        image_processor: CLIP image processor callable that returns a tensor.

    Returns:
        Tensor of shape (N, C, H, W) with augmentation applied.
    """
    image_tensors = [image_processor(img).unsqueeze(0) for img in images]
    image_batch = torch.cat(image_tensors, dim=0)
    image_batch = torchvision.transforms.RandomHorizontalFlip(p=0.5)(image_batch)
    return image_batch
