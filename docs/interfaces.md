# QR-ATS — Shared Technical Interface Contract

**Version:** 1.0-draft
**Status:** Pending team review
**Scope:** Dataset, backbone, corruptions, quality features, calibration, and evaluation.

## 1. Purpose

This document defines the shared data interfaces used by all QR-ATS components.

All team members must preserve consistent source identifiers, class ordering, data types, tensor shapes, and split boundaries.

## 2. Dataset Specification

- Dataset: CIFAR-10
- Official training images: 50,000
- Official test images: 10,000
- Image dimensions: 32 × 32
- Color space: RGB
- Number of classes: 10
- Class mapping: `manifests/class_map.json`

The official test set must remain isolated from training, calibration fitting, and hyperparameter selection.

## 3. Dataset Splits

| Split | Number of source images |
|---|---:|
| classifier_train | 40,000 |
| classifier_val | 5,000 |
| calibrator_fit | 4,000 |
| calibrator_dev | 1,000 |
| test | 10,000 |

The official training set is partitioned using a fixed stratified split with seed 2026.

The same split manifest must be reused across all backbone training seeds.

All five source-image partitions must be mutually exclusive.

## 4. Source Identifiers

Every original image must have a stable source identifier based on its original dataset index.

Format:

- Official training set: `train:00000` to `train:49999`
- Official test set: `test:00000` to `test:09999`

All corrupted versions of an original image must inherit its source identifier, split, and label.

Identifiers must not depend on DataLoader ordering, batch ordering, or shuffled dataset positions.

## 5. Dataset Record Schema

| Field | Type | Description |
|---|---|---|
| source_id | string | Stable original image identifier |
| split | string | Assigned dataset partition |
| label | integer | Class index from 0 to 9 |
| corruption_type | string | Clean or registered corruption |
| family | string | Corruption family |
| severity | integer | Corruption severity |
| image_rgb | uint8 array | Raw RGB image of shape (32, 32, 3) |

### Clean Image Rules

- corruption_type = clean
- family = clean
- severity = 0

### Corrupted Image Rules

- corruption_type must be a registered corruption.
- family must match the registered corruption family.
- severity must be an integer between 1 and 5.
- source_id, split, and label must match the original image.

## 6. Corruption Registry

| Family | Corruption types |
|---|---|
| clean | clean |
| noise | gaussian_noise, shot_noise, impulse_noise |
| blur | defocus_blur, glass_blur, motion_blur, zoom_blur |
| weather | snow, frost, fog, brightness |
| digital | contrast, elastic_transform, pixelate, jpeg_compression |

The corruption registry contains 15 corruption types across four non-clean families.

## 7. Unique Example Key

Each image condition is uniquely identified by:

`(source_id, corruption_type, severity)`

Example:

`("train:01234", "gaussian_noise", 2)`

The source identifier alone is not sufficient to identify a corrupted example.

Duplicate example keys are prohibited within a dataset or quality cache.

## 8. Image and Model Input Formats

### Raw Image

- Shape: (32, 32, 3)
- Layout: HWC
- Data type: uint8
- Value range: 0–255
- Color order: RGB

### Backbone Input

- Shape: (B, 3, 32, 32)
- Layout: BCHW
- Data type: float32
- Normalization: statistics computed from classifier_train only

Random cropping and horizontal flipping are applied only during classifier training.

### Quality Feature Input

Quality features must be computed from raw RGB pixels converted to float32 in the range [0, 1], before backbone normalization.

## 9. Backbone Output Contract

The backbone must return raw, unnormalized logits.

- Shape: (B, 10)
- Data type: float32
- Class ordering: identical to the class mapping
- All values must be finite.

Softmax must not be applied before exporting logits.

Backbone training seeds:

- 42
- 123
- 2026

Frozen checkpoints must be used in evaluation mode during logit extraction.

## 10. Logit Cache Contract

Each cached logit record contains:

- source_id
- corruption_type
- severity
- model_seed
- logits: float32 vector of length 10

Associated metadata must preserve split, label, and family.

The unique logit cache key is:

`(source_id, corruption_type, severity, model_seed)`

Logits must be extracted independently for each frozen backbone.

## 11. Quality Cache Contract

Each quality record contains:

- source_id
- corruption_type
- severity
- quality_features: float32 vector of length 6

The feature order is:

| Index | Feature |
|---:|---|
| 0 | brightness |
| 1 | contrast |
| 2 | sharpness |
| 3 | noise |
| 4 | clipping |
| 5 | blockiness |

All quality features must be finite.

Quality features are independent of backbone training seeds. The same generated image must be reused across backbone seeds.

Feature definitions must follow the research methodology.

## 12. Cache Alignment

Logit and quality records must be joined using the unique example key:

`(source_id, corruption_type, severity)`

For each model seed, the alignment must verify:

- No duplicate keys.
- No missing required keys.
- Consistent labels.
- Consistent split membership.
- Consistent corruption metadata.
- Correct vector dimensions.
- Finite numeric values.

Row position must never be used as an alignment identifier.

## 13. Calibration Input and Output

The calibrator receives:

- Raw logits for temperature scaling: shape (B, 10).
- Logit-summary features: shape (B, 13).
- Quality features: shape (B, 6).

The combined QR-ATS feature vector has shape (B, 19).

The calibrator produces one positive scalar temperature per example.

Calibrated probabilities must have shape (B, 10), contain finite values, and sum to one per example.

Temperature scaling must preserve the predicted class.

Labels may be used as optimization targets and evaluation targets, but never as inference features.

Source identifiers, split names, corruption types, families, severity levels, and clean reference images must not be supplied as calibration inference features.

## 14. Data Leakage Prevention

- Backbone training uses classifier_train only.
- Backbone checkpoint selection uses classifier_val only.
- Calibrator fitting uses calibrator_fit only.
- Calibrator development and hyperparameter selection use calibrator_dev only.
- Feature standardization statistics are fitted on the permitted calibration fitting partition only.
- Held-out corruption families must be excluded from fitting and development for the corresponding fold.
- Fit, development, and test caches must remain isolated.
- Final test evaluation requires protocol lock.
- Test results must not influence model selection or hyperparameter tuning.

Quality shuffling must be performed independently within the appropriate split and fold using registered seeds, whole feature vectors, and no labels.

The permutation manifest must be retained.

Test-time shuffling is an offline diagnostic only.

## 15. Ownership

| Student | Responsibility |
|---|---|
| Student 1 | Dataset, splits, backbone, checkpoints, logits |
| Student 2 | Corruptions, quality features, quality cache |
| Student 3 | Calibration methods, baselines, ablations |
| Student 4 | Evaluation, statistics, result aggregation |

## 16. Contract Acceptance Criteria

Before downstream implementation begins:

- The class mapping is consistent.
- Dataset record validation is implemented.
- Example key uniqueness is verified.
- Tensor shapes and data types are tested.
- Synthetic logit and quality fixtures are available.
- Cache alignment checks are implemented and tested.
- All team members review and approve the shared interface.

Changes to this contract must be documented, reviewed, and communicated to all team members.

## 17. Shared Synthetic Fixture

A deterministic synthetic fixture is available in `src/synthetic_fixture.py` for independent component development and interface testing.

Usage:

```python
from src.synthetic_fixture import make_synthetic_fixture

fixture = make_synthetic_fixture()

images = fixture["images"]
logits = fixture["logits"]
quality = fixture["quality"]
```

The fixture provides:

- 20 synthetic source identifiers.
- 320 image records.
- 960 logit records across three model seeds.
- 320 quality feature records.
- Separate calibration fitting and development partitions.
- Coverage of all ten class labels and all registered corruption types.

The fixture is explicitly marked with `synthetic=True`.

Its images, logits, quality features, and labels are artificial. They do not represent actual CIFAR-10 samples, benchmark corruptions, trained classifier outputs, or measured image-quality features.

Synthetic source identifiers must not be interpreted as verified membership in the real dataset split manifest.

The fixture must never be included in official experimental training, calibration, evaluation, or reported research results.

Run the interface tests using:

```bash
python -m pytest -q
```

## 18. Fixed Split Manifest Contract

### 18.1 Canonical Artifacts

The canonical dataset partition artifacts are:

- `manifests/split_ids.csv`
- `manifests/split_metadata.json`
- `manifests/class_map.json`
- `manifests/dataset_metadata.json`

All project components must use the same source assignments.

### 18.2 Manifest Schema

The CSV manifest contains exactly three columns:

| Field | Type | Description |
|---|---|---|
| source_id | string | Stable original CIFAR-10 image identifier |
| split | string | Assigned dataset partition |
| label | integer | Original class index from 0 to 9 |

The source identifier is derived from the original dataset index, not from a shuffled DataLoader position.

Training source identifiers range from `train:00000` to `train:49999`.

Official test source identifiers range from `test:00000` to `test:09999`.

### 18.3 Fixed Partition Counts

| Split | Records |
|---|---:|
| classifier_train | 40,000 |
| classifier_val | 5,000 |
| calibrator_fit | 4,000 |
| calibrator_dev | 1,000 |
| test | 10,000 |

Split seed: 2026.

These assignments remain identical across model seeds 42, 123, and 2026.

### 18.4 Manifest Integrity

The canonical manifest SHA256 is:

`a055613b77ac9ae9df31c6e37ac229ce3083797c0a2cefc3a696b04b9bf268b6`

The manifest contains 60,000 unique source identifiers with no missing identifiers or cross-split overlaps.

Independent validation against the original CIFAR-10 labels has passed.

The manifest uses UTF-8 encoding and LF line endings. Git attributes preserve the required line endings across operating systems.

### 18.5 Component Integration Rules

- Dataset loaders must select original images according to the manifest.
- Corrupted images must inherit the source identifier, split, and label of their original image.
- Logit records must preserve the manifest source assignments.
- Quality feature records must preserve the manifest source assignments.
- Calibration components must reject records from unauthorized splits.
- Evaluation components must enforce the experimental protocol lock before final test evaluation.
- No component may generate an independent replacement split.

The manifest establishes source-level partition membership. Additional runtime checks are required to enforce split isolation in loaders, caches, calibration fitting, and evaluation.

### 18.6 Verification Commands

```bash
python -m scripts.create_splits
python -m scripts.validate_splits
python -m pytest tests/test_splits.py -v
```

Any change to the fixed manifest requires explicit team review and corresponding updates to the experimental protocol and affected artifacts.

Implementation status: Completed and locally validated.

Team approval status: Pending.

## 19. Implemented Data Pipeline Interfaces

Implementation module: `src/data.py`.

### 19.1 Public functions and classes

| Interface | Responsibility |
|---|---|
| load_split_manifest | Load and validate the fixed split manifest |
| get_split_records | Select records belonging to an authorized partition |
| load_normalization | Load and validate training-only normalization metadata |
| RawCIFAR10Dataset | Return raw RGB images and stable metadata |
| load_preprocessing_config | Load and validate preprocessing settings |
| build_transform | Construct split-specific preprocessing |
| transform_image | Convert a validated raw RGB image to a model-input tensor |
| validate_model_input | Validate individual model-input tensors |
| ModelReadyCIFAR10Dataset | Return normalized tensors and metadata |
| validate_model_record | Validate individual model-ready records |
| load_dataloader_config | Validate DataLoader configuration |
| build_dataloader | Construct reproducible clean-data loaders |
| validate_model_batch | Validate clean model-input batches |

### 19.2 Raw image consumption

Corruption generation and quality-feature extraction must consume raw RGB images rather than normalized model-input tensors.

The raw image field is image_rgb.

Raw images have shape (32, 32, 3), RGB channel order, and uint8 dtype.

Corrupted records must preserve their original source_id, split, and label.

The canonical corruption-family field is family.

### 19.3 Classifier input consumption

The model-ready image field is image.

Individual model inputs have shape (3, 32, 32).

Batched model inputs have shape (B, 3, 32, 32).

Model inputs must be finite, contiguous float32 tensors.

Labels must be int64 tensors when batched.

The classifier must consume the image tensor and produce raw logits in the shared class order.

### 19.4 Reproducibility and access restrictions

The registered classifier seeds are 42, 123, and 2026.

The classifier_train DataLoader uses seeded random sampling.

All other authorized clean-data loaders use fixed manifest ordering.

No authorized image is discarded through drop_last.

Official test image access is blocked by the current dataset and DataLoader interfaces.

Batch validation must be explicitly invoked by the consuming training or extraction pipeline.

The current clean-data batch validator must not be used unchanged for corrupted-image batches.

### 19.5 Implementation validation

The complete real-data pipeline audit processed all 50,000 authorized images across 393 batches.

No missing source IDs, duplicate source IDs, cross-split overlaps, label mismatches, or invalid tensors were detected.

All 636 automated regression tests passed.

The complete implementation and reproduction instructions are documented in `docs/data_pipeline.md`.

GPU validation, corrupted-image integration, final protocol locking, and team approval remain pending.

## 20. Backbone Model Interface

Implementation: `src/model.py`

Configuration: `configs/backbone.yaml`

Detailed documentation: `docs/backbone.md`

### 20.1 Public Functions

| Function | Responsibility |
|---|---|
| load_model_config | Load and validate architecture settings |
| build_model | Construct an independent CIFAR-10 ResNet-18 |
| validate_model_input_batch | Validate batched model inputs |
| validate_model_logits | Validate batched PyTorch logits |
| forward_logits | Execute a validated forward pass |

### 20.2 Model Input Contract

- Type: PyTorch Tensor.
- Shape: (B, 3, 32, 32).
- Data type: torch.float32.
- Batch size: Positive.
- Memory layout: Contiguous.
- Values: Finite.
- Channel order: RGB.
- Normalization: Training-only statistics applied by the data pipeline.

The backbone must not apply additional normalization.

### 20.3 Model Output Contract

- Type: PyTorch Tensor.
- Shape: (B, 10).
- Data type: torch.float32.
- Values: Finite raw logits.
- Class order: Shared CIFAR-10 class map.
- Device: Same as the input tensor.

Softmax and temperature scaling are external to the backbone.

### 20.4 Model Lifecycle

The model factory returns a randomly initialized model with trainable parameters.

The caller is responsible for seed initialization, device placement, training mode, evaluation mode, gradient context, checkpoint loading, and parameter freezing.

For experimental logit extraction, the selected trained backbone must be frozen and placed in evaluation mode.

All calibration methods within a model seed must use the same frozen backbone checkpoint.

### 20.5 Cache Compatibility

Individual output vectors must be converted to NumPy float32 arrays of shape (10,) before constructing logit cache records.

The existing logit record contract and unique key definition remain unchanged.

The canonical metadata field name is `family`.

### 20.6 Validation Status

The backbone interface passed local CPU architecture, input/output, gradient flow, reproducibility, and real data integration tests.

All 192 model tests and all 828 project-wide tests passed.

The real data integration test processed 32 clean images from the four authorized training-origin splits.

No official test images were processed during model integration.

GPU validation, corrupted-image integration, trained checkpoint generation, and experimental logit extraction remain pending.

This interface remains subject to team review before the shared foundation is approved.
