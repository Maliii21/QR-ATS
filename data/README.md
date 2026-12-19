# Dataset Documentation

## 1. Dataset Overview

The QR-ATS project uses CIFAR-10 as the original image classification dataset and CIFAR-10-C as the corruption benchmark for final robustness and calibration evaluation.

The current preparation stage covers the original CIFAR-10 dataset only.

## 2. Official Source

- Dataset: CIFAR-10
- Authors: Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton
- Official website: https://www.cs.toronto.edu/~kriz/cifar.html
- Download URL: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
- Archive: `cifar-10-python.tar.gz`
- Download method: `torchvision.datasets.CIFAR10`
- Preparation date: 2026-12-18

## 3. Dataset Specifications

| Property | Value |
|---|---|
| Total images | 60,000 |
| Official training images | 50,000 |
| Official test images | 10,000 |
| Image resolution | 32 × 32 |
| Channels | 3 (RGB) |
| Raw image dtype | uint8 |
| Number of classes | 10 |
| Training images per class | 5,000 |

The fixed class ordering is stored in `manifests/class_map.json`.

## 4. Dataset Integrity

Expected and observed archive MD5:

`c58f30108f718f92721af3b95e74349a`

Observed archive SHA256:

`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`

The archive MD5 matched the expected reference value. The SHA256 checksum was calculated locally for reproducibility and future verification.

Dataset integrity, image dimensions, image data types, training class distribution, and class ordering were successfully verified.

## 5. Fixed Dataset Partitions

The original CIFAR-10 training set has been partitioned using a deterministic class-wise stratified splitting algorithm.

| Split | Total images | Images per class |
|---|---:|---:|
| classifier_train | 40,000 | 4,000 |
| classifier_val | 5,000 | 500 |
| calibrator_fit | 4,000 | 400 |
| calibrator_dev | 1,000 | 100 |
| test | 10,000 | 1,000 |
| Total | 60,000 | 6,000 |

### Splitting Configuration

- Split seed: 2026
- Stratified splitting: Enabled
- Algorithm: Class-wise NumPy random permutation
- NumPy version: 2.4.6
- Torchvision version: 0.29.2+cpu
- Manifest: `manifests/split_ids.csv`
- Metadata: `manifests/split_metadata.json`
- Manifest encoding: UTF-8
- Line endings: LF
- Manifest size: 1,710,022 bytes
- Total records: 60,000

### Manifest SHA256

`a055613b77ac9ae9df31c6e37ac229ce3083797c0a2cefc3a696b04b9bf268b6`

### Validation Results

- Unique source identifiers: 60,000
- Duplicate source identifiers: 0
- Missing source identifiers: 0
- Cross-split overlaps: 0
- Pairwise disjointness comparisons: 10
- Original label alignment: Passed
- Class balance verification: Passed
- Official test isolation: Passed
- Manifest checksum verification: Passed
- Repeated generation reproducibility: Passed
- Independent manifest validation: Passed

### Reproduction

From the project root, execute:

```bash
python -m scripts.create_splits
python -m scripts.validate_splits
```

The generation script verifies existing artifacts and refuses to overwrite differing split files.

The same fixed partitions must be used for all classifier seeds, calibration methods, corruption families, and evaluation experiments.

The official test set remains reserved for final evaluation after protocol locking. No model training or evaluation was performed during manifest preparation.

## 6. Reproduction Instructions

From the project root, activate the configured Python environment and execute:

```bash
python scripts/download_cifar10.py
```

The script downloads or verifies the dataset and performs integrity and structural checks.

Expected local directory structure:

```text
data/
    README.md
    cifar-10-python.tar.gz
    cifar-10-batches-py/
        batches.meta
        data_batch_1
        data_batch_2
        data_batch_3
        data_batch_4
        data_batch_5
        test_batch
```

## 7. Data Management

Raw dataset archives and extracted image files must not be committed to Git.

Dataset preparation scripts, documentation, class mappings, and reproducibility manifests are version-controlled.

Each team member should obtain the dataset from the official source using the provided download script.

## 8. Dataset Usage and Attribution

The dataset is intended for academic research in this project.

The original dataset authors and source must be acknowledged in the research paper.

Dataset-specific licensing and redistribution terms require further verification. No unrestricted redistribution rights are asserted.

## 9. Leakage Prevention

- No official test images may enter classifier training or calibration fitting.
- Normalization statistics must be calculated using classifier training images only.
- Data augmentation must be restricted to classifier training.
- Calibration fitting and development partitions must remain disjoint.
- Final test evaluation must not be performed before protocol locking.

Dataset preparation and integrity verification do not constitute model evaluation.

## 10. Current Status

- CIFAR-10 download: Completed.
- Archive integrity verification: Passed.
- Dataset structural validation: Passed.
- Training class distribution validation: Passed.
- Class map validation: Passed.
- Raw data Git protection: Verified.
- Stratified split generation: Completed.
- Manifest reproducibility verification: Passed.
- Independent manifest validation: Passed.
- CIFAR-10-C preparation: Pending.
- Training-only normalization statistics: Completed and validated.
- DataLoader implementation: Completed and validated.
- Model training and evaluation: Not started.
- Experimental protocol locking: Pending.

## Data Pipeline Implementation Status

The clean CIFAR-10 data pipeline has been implemented and locally validated.

Completed components include:

- Fixed stratified split manifest.
- Training-only RGB normalization statistics.
- Validated raw dataset interface.
- Split-specific preprocessing.
- Model-ready dataset interface.
- Reproducible clean-data DataLoaders.
- Automated contract and integration tests.
- Complete real-data pipeline audit.

Normalization metadata is stored in `manifests/normalization.json`.

The final pipeline audit processed all 50,000 authorized training-origin images with no missing source IDs, duplicate source IDs, cross-split overlaps, or label mismatches.

Official test image access remains blocked by the current data-loading interfaces.

All 636 automated regression tests passed.

For implementation details and reproduction commands, see `docs/data_pipeline.md`.

Raw dataset files remain excluded from version control.

CIFAR-10-C preparation, classifier training, calibration experiments, dataset usage-term verification, and final protocol locking remain pending.