# OpenFlamingo Data Preparation

> Convert raw LAION and MMC4 datasets into WebDataset tar shards for efficient distributed training of OpenFlamingo vision-language models.

## Overview

### What is this?

This repository provides an end-to-end data preparation pipeline for [OpenFlamingo](https://github.com/mlfoundations/open_flamingo) training data. It takes raw datasets (LAION image-caption pairs and MMC4 interleaved image-text documents) and converts them into the WebDataset tar shard format that the OpenFlamingo training pipeline consumes.

### Why use this?

OpenFlamingo trains on two complementary data sources: LAION (single image-caption pairs) and MMC4 (multi-image interleaved documents). The training pipeline requires these datasets in WebDataset tar format for efficient streaming and distributed loading. While LAION data is typically already available as WebDataset shards, MMC4 data ships as ZIP archives of JSON files plus separately downloaded images. This pipeline handles the conversion, validation, and loading configuration needed before training can begin.

### When to use this?

Use this workflow when:

- Setting up training data for an OpenFlamingo model for the first time
- Converting new MMC4 shards from their original ZIP+JSON+images format
- Validating that LAION shards are properly formatted before starting training
- Configuring the data loading pipeline parameters for a new training run

**Example use cases:**

- Converting the full MMC4 dataset (~23K ZIP shards) into WebDataset tars
- Checking that downloaded LAION-2B shards have both images and captions
- Tuning data pipeline parameters like batch size, image-text similarity thresholds, and shuffle buffer sizes

---

## Quick Start

### Prerequisites

- Python 3.10+
- Disk space for raw datasets and output shards (MMC4 conversion roughly doubles storage)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mlfoundations-open-flamingo-data-preparation.git
cd workflow-mlfoundations-open-flamingo-data-preparation
pip install -r requirements.txt
```

### Basic Usage

```bash
# 1. Convert MMC4 ZIP archives to WebDataset tar shards
python scripts/convert_mmc4.py \
    --output_dir /data/mmc4/wds_shards \
    --zip_files "/data/mmc4/raw/shard_{0..23098}.zip" \
    --image_dir /data/mmc4/images

# 2. Validate LAION shards
python scripts/validate_shards.py \
    --shard_pattern "/data/laion/shard-{0000..0999}.tar"

# 3. Verify pipeline configuration
python scripts/configure_pipeline.py --config config/default.yaml
```

---

## Project Structure

```
workflow-mlfoundations-open-flamingo-data-preparation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── converters/
│   │   ├── __init__.py
│   │   └── mmc4_converter.py     # MMC4 ZIP+JSON → WebDataset conversion
│   ├── validators/
│   │   ├── __init__.py
│   │   └── laion_validator.py    # LAION shard integrity checking
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── image_preprocessing.py  # Image tensor conversion + augmentation
│   │   └── text_preprocessing.py   # Flamingo tokenization (LAION + MMC4)
│   ├── loaders/
│   │   ├── __init__.py
│   │   └── pipeline.py           # WebDataset streaming pipeline assembly
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── data_utils.py         # Shared epoch, shard shuffling, tar parsing
├── scripts/
│   ├── convert_mmc4.py           # Entry point: MMC4 conversion
│   ├── validate_shards.py        # Entry point: shard validation
│   └── configure_pipeline.py     # Entry point: pipeline configuration
└── tests/
    ├── __init__.py
    ├── test_validators.py
    └── test_config.py
```

**Why this structure?** This is a data processing pipeline with distinct stages (extract/convert, validate, load), so the code is organized by responsibility: `converters/` handles format conversion, `validators/` handles integrity checks, `preprocessing/` handles per-sample transformations, and `loaders/` assembles the streaming pipeline. This mirrors an ETL pattern where each stage can be tested and run independently.

---

## Configuration

All pipeline parameters can be set via `config/default.yaml` or CLI arguments. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| **MMC4 Conversion** | | |
| `mmc4_conversion.zip_files` | Brace-expandable glob for MMC4 ZIP archives | — |
| `mmc4_conversion.image_dir` | Directory with downloaded images by shard index | — |
| `mmc4_conversion.output_dir` | Output directory for tar shards | — |
| `mmc4_conversion.num_files_per_shard` | ZIP archives per output tar | `1000` |
| **LAION Validation** | | |
| `laion_validation.shard_pattern` | Glob for LAION tar shards | — |
| `laion_validation.max_shards_to_check` | Shards to validate (0=all) | `10` |
| **Data Loading** | | |
| `data_loading.laion.batch_size` | LAION batch size | `128` |
| `data_loading.laion.max_tokens` | Max caption tokens | `32` |
| `data_loading.mmc4.batch_size` | MMC4 batch size | `128` |
| `data_loading.mmc4.max_tokens` | Max interleaved tokens | `256` |
| `data_loading.mmc4.textsim_threshold` | Image-text similarity cutoff | `30.0` |
| `data_loading.mmc4.min_num_images` | Min images per sequence | `1` |
| `data_loading.mmc4.max_num_images` | Max images per sequence | `6` |
| `data_loading.seed` | Random seed for shuffling | `42` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Obtain Raw Datasets

Download the source datasets:

- **LAION**: Use [img2dataset](https://github.com/rom1504/img2dataset) to download LAION-2B as WebDataset tar shards. Each shard should contain `{jpg/png/jpeg, txt}` file pairs.
- **MMC4**: Download the [MMC4 dataset](https://github.com/allenai/mmc4) ZIP archives and their corresponding images. Images should be organized in subdirectories by shard index (e.g., `images/0/`, `images/1/`, ...).

#### Step 2: Convert MMC4 to WebDataset

```bash
python scripts/convert_mmc4.py \
    --output_dir /data/mmc4/wds_shards \
    --zip_files "/data/mmc4/raw/shard_{0..23098}.zip" \
    --image_dir /data/mmc4/images \
    --num_files_per_shard 1000
```

This reads each ZIP archive, extracts the JSON documents, loads images from disk, encodes them as base64, and writes combined JSON samples into WebDataset tar files at `{output_dir}/%09d.tar`.

Images that were not successfully downloaded (HTTP 404) are handled gracefully with a warning.

#### Step 3: Validate LAION Shards

```bash
python scripts/validate_shards.py \
    --shard_pattern "/data/laion/shard-{0000..0999}.tar" \
    --max_shards 10
```

This checks that each tar sample has both an image and caption. Samples missing either are filtered out during training, but validation helps catch data issues early.

#### Step 4: Configure Data Loading

```bash
python scripts/configure_pipeline.py --config config/default.yaml
```

Edit `config/default.yaml` to set shard paths, batch sizes, and preprocessing parameters for your training run. The key parameters to tune are:

- **Batch sizes**: `laion.batch_size` and `mmc4.batch_size` depend on GPU memory
- **Similarity threshold**: `mmc4.textsim_threshold` controls how aggressively low-similarity images are filtered
- **Image count limits**: `mmc4.min_num_images` / `mmc4.max_num_images` control interleaved sequence length

### Advanced Options

#### LAION Text Format

LAION captions are formatted as:
```
<image>{caption}<|endofchunk|>{eos_token}
```
Truncated to 32 tokens by default.

#### MMC4 Image-Text Alignment

The MMC4 pipeline uses the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) to find optimal one-to-one assignments between images and sentences based on a precomputed similarity matrix. Only assignments above the similarity threshold are kept.

#### Distributed Training Support

The data pipeline supports distributed training with deterministic shard shuffling. Set `data_loading.seed` for reproducibility across workers and epochs. The pipeline automatically splits shards by node and worker using `wds.split_by_node` and `wds.split_by_worker`.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows PEP 8 with type hints on all function signatures.

---

## References

- [OpenFlamingo Repository](https://github.com/mlfoundations/open_flamingo) — Original implementation
- [WebDataset Documentation](https://github.com/webdataset/webdataset) — Tar-based dataset format
- [MMC4 Dataset](https://github.com/allenai/mmc4) — Multimodal C4 dataset
- [LAION-2B](https://laion.ai/blog/laion-5b/) — Large-scale image-text dataset
- [img2dataset](https://github.com/rom1504/img2dataset) — Tool for downloading LAION shards

---

## License

This project is provided under the MIT License. The original OpenFlamingo code is licensed under its own terms — see the [OpenFlamingo repository](https://github.com/mlfoundations/open_flamingo) for details.
