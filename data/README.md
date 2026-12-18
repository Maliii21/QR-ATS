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

## 5. Planned Dataset Partitions

| Split | Number of original images |
|---|---:|
| classifier_train | 40,000 |
| classifier_val | 5,000 |
| calibrator_fit | 4,000 |
| calibrator_dev | 1,000 |
| test | 10,000 |

The first four partitions will be generated exclusively from the official training set using a fixed stratified split with seed 2026.

The official test set remains separate and is reserved for final evaluation after protocol locking.

The actual split manifest has not yet been generated at this preparation stage.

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
- Stratified split generation: Pending.
- CIFAR-10-C preparation: Pending.
- Model training and evaluation: Not started.