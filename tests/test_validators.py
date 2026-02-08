"""Tests for LAION shard validation logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.validators.laion_validator import filter_no_caption_or_no_image


def test_filter_valid_sample_jpg():
    sample = {"jpg": b"image_data", "txt": "a caption"}
    assert filter_no_caption_or_no_image(sample) is True


def test_filter_valid_sample_png():
    sample = {"png": b"image_data", "txt": "a caption"}
    assert filter_no_caption_or_no_image(sample) is True


def test_filter_valid_sample_jpeg():
    sample = {"jpeg": b"image_data", "txt": "a caption"}
    assert filter_no_caption_or_no_image(sample) is True


def test_filter_missing_caption():
    sample = {"jpg": b"image_data"}
    assert filter_no_caption_or_no_image(sample) is False


def test_filter_missing_image():
    sample = {"txt": "a caption"}
    assert filter_no_caption_or_no_image(sample) is False


def test_filter_empty_sample():
    sample = {}
    assert filter_no_caption_or_no_image(sample) is False


def test_filter_multiple_formats():
    sample = {"jpg": b"data", "png": b"data", "txt": "caption"}
    assert filter_no_caption_or_no_image(sample) is True
