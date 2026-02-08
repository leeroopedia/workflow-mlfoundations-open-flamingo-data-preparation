"""Tests for configuration loading."""

import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, config_to_namespace


def test_load_config():
    config_data = {
        "mmc4_conversion": {
            "output_dir": "/tmp/test",
            "num_files_per_shard": 500,
        }
    }
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(config_data, f)
        f.flush()
        config = load_config(f.name)

    assert config["mmc4_conversion"]["output_dir"] == "/tmp/test"
    assert config["mmc4_conversion"]["num_files_per_shard"] == 500


def test_config_to_namespace():
    data_config = {
        "laion": {
            "shards": "test-{0..9}.tar",
            "batch_size": 64,
            "train_num_samples": 100000,
        },
        "mmc4": {
            "shards": "mmc4-{0..9}.tar",
            "batch_size": 32,
            "train_num_samples": 50000,
            "textsim_threshold": 25.0,
            "min_num_images": 2,
            "max_num_images": 4,
        },
        "num_workers": 2,
        "seed": 123,
    }
    ns = config_to_namespace(data_config)

    assert ns.laion_shards == "test-{0..9}.tar"
    assert ns.batch_size_laion == 64
    assert ns.train_num_samples_laion == 100000
    assert ns.mmc4_shards == "mmc4-{0..9}.tar"
    assert ns.batch_size_mmc4 == 32
    assert ns.mmc4_textsim_threshold == 25.0
    assert ns.mmc4_min_num_images == 2
    assert ns.mmc4_max_num_images == 4
    assert ns.workers == 2
    assert ns.seed == 123


def test_config_to_namespace_defaults():
    data_config = {}
    ns = config_to_namespace(data_config)

    assert ns.batch_size_laion == 128
    assert ns.batch_size_mmc4 == 128
    assert ns.workers == 4
    assert ns.seed == 42
    assert ns.world_size == 1
    assert ns.dataset_resampled is False
