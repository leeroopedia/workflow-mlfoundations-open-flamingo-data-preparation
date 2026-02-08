"""
Text preprocessing for the OpenFlamingo training pipeline.

Handles tokenization of LAION captions and MMC4 interleaved image-text
sequences with Flamingo special tokens (<image>, <|endofchunk|>).

Reference: open_flamingo/train/data.py
  - preprocess_laion_text (L56-72)
  - preprocess_interleaved (L138-268)
"""

import base64
import io
import json
import logging
import random
import re
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

from src.preprocessing.image_preprocessing import preprocess_image

logger = logging.getLogger(__name__)

# Minimum image size in KB to keep
MIN_KB = 10
N_CHANNELS = 3


def preprocess_laion_text(
    captions: List[str],
    tokenizer,
    max_tokens: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize LAION captions with Flamingo special tokens.

    Each caption is wrapped as: ``<image>{caption}<|endofchunk|>{eos_token}``
    and tokenized with right-side padding, truncated to max_tokens.

    Args:
        captions: List of raw caption strings.
        tokenizer: HuggingFace tokenizer with ``<image>`` and ``<|endofchunk|>``
            special tokens.
        max_tokens: Maximum token length (default 32).

    Returns:
        Tuple of (input_ids, attention_mask), each of shape (B, T).
    """
    tokenizer.padding_side = "right"
    formatted = [
        f"<image>{s.strip()}<|endofchunk|>{tokenizer.eos_token}" for s in captions
    ]
    text = tokenizer(
        formatted,
        max_length=max_tokens,
        padding="longest",
        truncation="only_first",
        return_tensors="pt",
    )
    return text["input_ids"], text["attention_mask"]


def preprocess_interleaved(
    sample: tuple,
    tokenizer,
    clip_processor: Callable,
    sim_threshold: float,
    min_num_images: int,
    max_num_images: int,
    max_tokens: int = 256,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Preprocess an MMC4 interleaved image-text sequence.

    Decodes base64 images from the JSON document, applies image-text similarity
    filtering using the Hungarian algorithm, and constructs an interleaved
    sequence with ``<image>`` and ``<|endofchunk|>`` tokens.

    Args:
        sample: Tuple containing a single JSON string from the WebDataset.
        tokenizer: HuggingFace tokenizer with Flamingo special tokens.
        clip_processor: CLIP image processor callable.
        sim_threshold: Minimum image-text similarity score to keep an image.
        min_num_images: Minimum images required per sequence.
        max_num_images: Maximum images per sequence.
        max_tokens: Maximum token length for the text (default 256).

    Returns:
        Tuple of (images_tensor, (input_ids, attention_mask)) where
        images_tensor has shape (max_num_images, C, H, W) and text
        tensors have shape (1, T).

    Raises:
        ValueError: If no valid images remain after filtering, or if the
            sequence has fewer than min_num_images after truncation.
    """
    info = json.loads(sample[0])

    # Handle ChatGPT-generated sequences
    if "is_gpt" in info:
        return _preprocess_gpt_interleaved(
            info, tokenizer, clip_processor, min_num_images, max_num_images, max_tokens
        )

    sentences = info["text_list"]
    sim_matrix = info["similarity_matrix"]

    # Load and validate images
    valid_images, valid_image_indices = [], []
    for i, sample_image in enumerate(info["image_info"]):
        if "image_base64" not in sample_image:
            continue
        image_base64 = sample_image["image_base64"]
        rawbytes = base64.b64decode(image_base64)

        # Filter images smaller than MIN_KB
        if len(rawbytes) // 1000 <= MIN_KB:
            continue

        image = Image.open(io.BytesIO(rawbytes)).convert("RGB")
        valid_images.append(image)
        valid_image_indices.append(i)

    if len(valid_image_indices) == 0:
        raise ValueError("No images in sample")

    # Use Hungarian algorithm for image-text assignment
    sim_matrix = np.array(sim_matrix)[valid_image_indices]
    cost_matrix = -sim_matrix
    image_indices, sentence_indices = linear_sum_assignment(cost_matrix)

    # Filter by similarity threshold
    images, sentence_ixs = [], []
    for i, sim_ix in zip(image_indices, sentence_indices):
        sim_score = sim_matrix[i][sim_ix]
        if sim_score < sim_threshold:
            continue
        images.append(valid_images[i])
        sentence_ixs.append(sim_ix)

    if len(images) == 0:
        raise ValueError("No images in sample")

    # Preprocess and pad images
    images_tensors = preprocess_image(images, clip_processor)
    keep_ixs = range(min(len(images_tensors), max_num_images))
    images_tensors = images_tensors[keep_ixs]
    sentence_ixs = [sentence_ixs[ix] for ix in keep_ixs]

    if len(images_tensors) < max_num_images:
        zero_padding = torch.zeros(
            (
                max_num_images - len(images_tensors),
                N_CHANNELS,
                images_tensors[0].shape[1],
                images_tensors[0].shape[2],
            ),
            dtype=torch.float,
        )
        images_tensors = torch.cat((images_tensors, zero_padding), dim=0)

    # Construct interleaved text with special tokens
    for ix in sentence_ixs:
        sentences[ix] = f"<|endofchunk|><image>{sentences[ix]}"

    text = " ".join(sentences)
    text = text.replace("<|endofchunk|>", "", 1)  # Remove first eoc
    text = (
        text.replace(" <|endofchunk|>", "<|endofchunk|>")
        .replace("<image> ", "<image>")
        .replace(" <image>", "<image>")
    )
    text = f"{text}<|endofchunk|>{tokenizer.eos_token}"

    tokenizer.padding_side = "right"
    text_tensor = tokenizer(
        text,
        max_length=max_tokens,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    # Reject sequences with too few images after truncation
    image_token_id = tokenizer.additional_special_tokens_ids[
        tokenizer.additional_special_tokens.index("<image>")
    ]
    num_images = torch.count_nonzero(text_tensor["input_ids"] == image_token_id)

    if num_images < min_num_images:
        raise ValueError(f"Fewer than {min_num_images} images in sample")
    elif num_images == 1 and random.random() <= 0.5:
        raise ValueError("Only one image in sample")

    # Avoid single image at end (all labels would be -100)
    if num_images == 1 and text_tensor["input_ids"][:, -1] == image_token_id:
        raise ValueError(
            "Only one image at the end of sample, so labels will all be -100"
        )

    return (images_tensors, (text_tensor["input_ids"], text_tensor["attention_mask"]))


def _preprocess_gpt_interleaved(
    info: dict,
    tokenizer,
    clip_processor: Callable,
    min_num_images: int,
    max_num_images: int,
    max_tokens: int = 256,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Preprocess a ChatGPT-generated image-text sequence.

    Args:
        info: Parsed JSON document with 'example' and 'image_map' fields.
        tokenizer: HuggingFace tokenizer with Flamingo special tokens.
        clip_processor: CLIP image processor callable.
        min_num_images: Minimum images required per sequence.
        max_num_images: Maximum images per sequence.
        max_tokens: Maximum token length for the text.

    Returns:
        Tuple of (images_tensor, (input_ids, attention_mask)).

    Raises:
        ValueError: If sequence has fewer than min_num_images after truncation.
    """
    text = info["example"]
    text = re.sub(r"_!_IMAGE\d+_!_", "<|endofchunk|><image>", text)

    # Decode images from base64
    images = []
    for image_key in range(1, len(info["image_map"]) + 1):
        image_base64 = info["image_map"][f"_!_IMAGE{image_key}_!_"]["base64_image"]
        rawbytes = base64.b64decode(image_base64)
        images.append(Image.open(io.BytesIO(rawbytes)).convert("RGB"))

    # Preprocess and pad images
    images_tensors = preprocess_image(images, clip_processor)
    keep_ixs = range(min(len(images_tensors), max_num_images))
    images_tensors = images_tensors[keep_ixs]

    if len(images_tensors) < max_num_images:
        zero_padding = torch.zeros(
            (max_num_images - len(images_tensors), 3, 224, 224), dtype=torch.float
        )
        images_tensors = torch.cat((images_tensors, zero_padding), dim=0)

    # Clean up text formatting
    text = text.replace("<|endofchunk|>", "", 1)
    text = (
        text.replace(" <|endofchunk|>", "<|endofchunk|>")
        .replace("<image> ", "<image>")
        .replace(" <image>", "<image>")
    )

    # Truncate to max_num_images
    indices = [m.start() for m in re.finditer("<image>", text)]
    if len(indices) > max_num_images:
        start_index = indices[max_num_images - 1]
        text = text[:start_index]

    text = f"{text}<|endofchunk|>{tokenizer.eos_token}"
    tokenizer.padding_side = "right"
    text_tensor = tokenizer(
        text,
        max_length=max_tokens,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    # Reject sequences with too few images
    image_token_id = tokenizer.additional_special_tokens_ids[
        tokenizer.additional_special_tokens.index("<image>")
    ]
    num_images = torch.count_nonzero(text_tensor["input_ids"] == image_token_id)
    if num_images < min_num_images:
        raise ValueError(f"Fewer than {min_num_images} images in sample")

    return (images_tensors, (text_tensor["input_ids"], text_tensor["attention_mask"]))
