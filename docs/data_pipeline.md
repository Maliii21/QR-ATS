# CIFAR-10 Data Pipeline

## 1. Purpose

This document describes the implemented CIFAR-10 data pipeline for QR-ATS and its reproducibility, validation, and split-isolation requirements.

The pipeline provides raw RGB images and model-ready tensors while preserving stable source identifiers and experimental metadata.

Implementation status: implemented and locally validated.

Validation date: 2026-12-18.

## 2. Dataset Partitions

| Split | Number of images | Images per class |
|---|---:|---:|
| classifier_train | 40,000 | 4,000 |
| classifier_val | 5,000 | 500 |
| calibrator_fit | 4,000 | 400 |
| calibrator_dev | 1,000 | 100 |
| test | 10,000 | 1,000 |

The four development partitions are derived exclusively from the official CIFAR-10 training dataset.

The official test partition is reserved for final evaluation after protocol locking.

The fixed stratified partition seed is 2026.

The registered classifier seeds are 42, 123, and 2026.

The canonical split manifest is stored at:

`manifests/split_ids.csv`

Manifest SHA256:

`a055613b77ac9ae9df31c6e37ac229ce3083797c0a2cefc3a696b04b9bf268b6`

## 3. Training-only Normalization

Channel statistics are calculated exclusively from the 40,000 classifier_train images.

No augmentation is applied during statistics estimation.

The computation uses float64 accumulation over 40,960,000 pixels per channel.

The population standard deviation is used.

Channel order: RGB.

Input pixel range: [0, 1].

| Channel | Mean | Standard deviation |
|---|---:|---:|
| Red | 0.49119077598422173 | 0.24708890988402835 |
| Green | 0.48197668562346835 | 0.2435615974379571 |
| Blue | 0.4462257262944242 | 0.2618194366558455 |

Normalization metadata:

`manifests/normalization.json`

Normalization metadata SHA256:

`017f4cea0373110d7c1e358a2157c9f6abd25ee304062da1e69774956d0919cb`

The same fixed normalization statistics are used for all authorized model-input partitions.

## 4. Raw Dataset Interface

Implementation:

`src/data.py`

Class:

`RawCIFAR10Dataset`

The raw dataset returns a dictionary containing:

- source_id
- split
- label
- corruption_type
- family
- severity
- image_rgb

The raw image is a NumPy array with shape (32, 32, 3), RGB channel order, and uint8 dtype.

Clean records use corruption_type = clean, family = clean, and severity = 0.

Returned images are independent copies of the underlying dataset images.

No augmentation or normalization is applied at this stage.

The raw dataset is the appropriate starting point for corruption generation and image-quality feature extraction.

## 5. Model-ready Dataset Interface

Class:

`ModelReadyCIFAR10Dataset`

This class composes the raw dataset with the configured preprocessing pipeline.

The returned dictionary contains:

- source_id
- split
- label
- corruption_type
- family
- severity
- image

The image field is a contiguous, finite PyTorch float32 tensor with shape (3, 32, 32).

The original metadata is preserved.

The model-ready dataset is intended for classifier input rather than raw image-quality feature extraction.

## 6. Preprocessing

### 6.1 Classifier training

The classifier_train pipeline applies:

1. Conversion from RGB NumPy array to PIL image.
2. Random crop of size 32 with padding 4.
3. Random horizontal flip with probability 0.5.
4. Conversion to a float32 tensor in [0, 1].
5. Normalization using fixed classifier_train channel statistics.

### 6.2 Evaluation and calibration partitions

The classifier_val, calibrator_fit, and calibrator_dev pipelines apply:

1. Conversion to PIL image.
2. Conversion to a float32 tensor in [0, 1].
3. Normalization using fixed classifier_train channel statistics.

No random augmentation is applied to these partitions.

## 7. DataLoader Interface

Factory function:

`build_dataloader(split, seed, ...)`

Default configuration:

- Training batch size: 128.
- Evaluation batch size: 128.
- Number of workers: 0.
- Training shuffle: enabled.
- Evaluation shuffle: disabled.
- Drop last batch: disabled.
- Pin memory: disabled by default.
- Persistent workers: disabled.

Each DataLoader receives an independent seeded PyTorch generator.

The worker initialization function is configured for future multi-worker execution.

For reproducible training, initialize the global random state using seed_everything before constructing the training pipeline.

Do not reset the random state at every epoch.

## 8. Batch Contract

| Field | Type or shape |
|---|---|
| image | torch.float32, (B, 3, 32, 32) |
| label | torch.int64, (B,) |
| severity | torch.int64, (B,) |
| source_id | Sequence of B strings |
| split | Sequence of B strings |
| corruption_type | Sequence of B strings |
| family | Sequence of B strings |

B denotes the actual batch size, including smaller final batches.

The validate_model_batch function checks tensor properties, metadata consistency, expected split, clean-record requirements, and within-batch source-ID uniqueness.

Batch validation is explicitly invoked by the caller. It is not automatically applied by the DataLoader.

Manifest membership and cross-batch coverage are verified by the full-epoch audit.

## 9. Real-data Integration Audit

The complete authorized data pipeline was audited on CPU using PyTorch 2.16.0+cpu and seed 42.

| Split | Images | Batches | Final batch |
|---|---:|---:|---:|
| classifier_train | 40,000 | 313 | 64 |
| classifier_val | 5,000 | 40 | 8 |
| calibrator_fit | 4,000 | 32 | 32 |
| calibrator_dev | 1,000 | 8 | 104 |
| Total | 50,000 | 393 | — |

Observed audit results:

- Unique source IDs: 50,000.
- Missing source IDs: 0.
- Duplicate source IDs: 0.
- Cross-split source-ID overlaps: 0.
- Label mismatches: 0.
- Invalid model-input tensors: 0.
- Official test images loaded during the pipeline audit: 0.
- Audit execution time: 49.81 seconds.
- Final audit status: PASSED.

Training records were shuffled.

Evaluation and calibration records followed the fixed manifest order.

All four authorized partitions retained their expected class distributions.

## 10. Automated Validation

The complete regression suite passed 636 tests with no failures or skips.

The DataLoader-specific suite contains 114 passing tests.

Validation includes:

- Manifest integrity and partition consistency.
- Normalization statistics and metadata.
- Raw dataset contracts.
- Training and evaluation transforms.
- Model-ready dataset contracts.
- DataLoader configuration and batch contracts.
- Same-seed reproducibility.
- Different-seed sampling.
- Full synthetic epoch coverage.
- Real-data integration.
- Official test access protection.

## 11. Reproduction Commands

Run the following commands from the project root using the configured Python environment.

```bash
python -m scripts.validate_splits
python -m scripts.compute_normalization
python -m scripts.audit_data_pipeline
python -m pytest -q
```

The normalization script verifies existing metadata rather than silently replacing inconsistent artifacts.

The split manifest and normalization metadata use LF line endings to preserve reproducibility hashes.

## 12. Storage Management

Raw datasets, model checkpoints, and generated caches are excluded from Git.

The local Windows development environment stores project data, Python environment files, temporary files, and major library caches on drive D.

These local storage paths are machine-specific and are not required by the portable data interfaces.

## 13. Limitations and Pending Work

- GPU execution and multi-worker reproducibility have not yet been validated.
- The current dataset and DataLoader interfaces serve clean CIFAR-10 records.
- Corrupted-image generation and corrupted-image model-input integration remain separate work packages.
- Official test access is blocked by the current interfaces; the final protocol-lock mechanism remains pending.
- Source-ID disjointness does not establish the absence of visually identical images.
- Dataset usage terms remain subject to verification.
- Team review and integration approval remain pending.

No classifier training, classifier performance evaluation, or calibration experiments were performed during this data pipeline audit.