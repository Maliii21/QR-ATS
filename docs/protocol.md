# QR-ATS — Experimental Research Protocol

**Version:** 1.0-draft
**Status:** Unlocked — pending team approval

## 1. Research Objective

Investigate whether explicit image-quality information provides incremental value beyond strong logit-based adaptive calibration under unseen corruption families.

The proposed QR-ATS method uses a quality-dependent residual correction to a logit-driven temperature while preserving the frozen classifier's predicted class.

The study does not claim to be the first image-quality-aware calibration method.

## 2. Research Questions and Hypotheses

- **RQ1 / H1:** QR-ATS reduces macro held-out NLL compared with a capacity-matched logits-only calibrator.
- **RQ2 / H2:** Calibration gains vary across corruption families and severity levels, with smaller or absent gains under some conditions.
- **RQ3 / H3:** Genuine image-quality features outperform shuffled quality features under an identical calibration architecture and training budget.

## 3. Dataset and Partitioning

Primary benchmarks:

- CIFAR-10
- CIFAR-10-C

| Partition | Source images | Permitted use |
|---|---:|---|
| classifier_train | 40,000 | Backbone training |
| classifier_val | 5,000 | Backbone validation and checkpoint selection |
| calibrator_fit | 4,000 | Calibrator and feature scaler fitting |
| calibrator_dev | 1,000 | Calibrator development and hyperparameter selection |
| test | 10,000 | Final evaluation only |

The official CIFAR-10 training set is partitioned using class-stratified sampling with split seed 2026.

The same immutable split manifest must be used across all backbone seeds.

All partitions must be mutually exclusive at the source-image level.

Corrupted copies inherit their original source identifiers, labels, and split membership.

The split manifest and dataset artifacts must be verified and hashed.

## 4. Backbone Training Protocol

Use a CIFAR-adapted ResNet-18 trained from scratch.

| Setting | Value |
|---|---|
| First convolution | 3 × 3, stride 1 |
| Initial max-pooling | Disabled |
| Output classes | 10 |
| Training seeds | 42, 123, 2026 |
| Epochs | 60 |
| Batch size | 128 |
| Optimizer | SGD |
| Initial learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Scheduler | Cosine annealing |
| Loss | Cross-entropy |
| Checkpoint selection | Lowest clean validation NLL |

Normalization statistics must be computed from classifier_train only.

Random cropping with padding 4 and horizontal flipping are permitted only during backbone training.

A two-epoch GPU pilot with seed 42 must be completed before full-scale training.

Pilot checkpoints must not be substituted for final experimental checkpoints.

After training, freeze all backbone parameters and use evaluation mode, including frozen BatchNorm statistics.

## 5. Corruption Generation

Use 15 corruption types grouped into four families.

| Family | Corruption types |
|---|---|
| Noise | gaussian_noise, shot_noise, impulse_noise |
| Blur | defocus_blur, glass_blur, motion_blur, zoom_blur |
| Weather | snow, frost, fog, brightness |
| Digital | contrast, elastic_transform, pixelate, jpeg_compression |

Each corruption has five severity levels.

For calibration fitting and development, generate one corrupted copy per corruption type per original image, in addition to the clean image.

For each class and corruption type, use a seeded permutation of source identifiers and cycle through severity levels 1–5.

Generated images must be deterministic and reused across backbone seeds.

Expected row counts before fold filtering:

| Partition | Clean | Corrupted | Total |
|---|---:|---:|---:|
| calibrator_fit | 4,000 | 60,000 | 64,000 |
| calibrator_dev | 1,000 | 15,000 | 16,000 |
| Total | 5,000 | 75,000 | 80,000 |

Use pinned and attributed CIFAR-specific benchmark corruption functions.

Final evaluation must use the published CIFAR-10-C arrays rather than newly generated test corruptions.

Verify dataset checksums, usage terms, image shapes, labels, severity blocks, and source ordering.

Any mismatch in corruption generation must be resolved or disclosed before final testing.

## 6. Leave-One-Corruption-Family-Out Protocol

| Fold | Held-out family | Seen families |
|---|---|---|
| 1 | noise | blur, weather, digital |
| 2 | blur | noise, weather, digital |
| 3 | weather | noise, blur, digital |
| 4 | digital | noise, blur, weather |

For each fold:

1. Include clean images and the three seen families in calibrator fitting and development.
2. Exclude every type and severity belonging to the held-out family.
3. Fit feature standardization using permitted fit rows only.
4. Select calibration hyperparameters using permitted development rows only.
5. Evaluate the frozen calibrator on the official held-out corruption family after protocol lock.
6. Evaluate the official clean test set separately.

Three backbone seeds and four folds produce 12 seed/fold combinations per method.

## 7. Calibration Protocol

The frozen classifier produces 10 raw logits.

QR-ATS uses:

- 13 logit-summary features.
- 6 image-quality features.
- A logit-driven base temperature.
- A bounded quality-dependent residual correction.

Feature standardization uses fit-only means and population standard deviations. Use scale 1 when standard deviation is below 0.000001 and clip standardized features to [-5, 5].

The temperature is defined as:

T(x) = 0.1 + 9.9 × sigmoid(a(l) + δ)

δ = 2 × tanh(b(l, q))

Calibrated probabilities are obtained by applying softmax to the original logits divided by T(x).

The base branch is fitted first and then frozen before residual training.

Calibration weighting:

- Clean examples: 20%.
- Three seen corruption families: 80%, divided equally.
- Corruption types and severities receive equal weight within each family.

Stage 1:

- Weighted NLL.
- Adam optimizer.
- Learning rate: 0.001.
- Batch size: 512.
- Maximum epochs: 40.
- Development patience: 5.

Stage 2:

- Frozen base branch.
- Weighted NLL plus a weighted squared residual penalty.
- Maximum epochs: 50.
- Development patience: 5.
- Four trials combining learning rates {0.0003, 0.001} and residual penalty weights {0, 0.001}.

Select the lowest weighted development NLL using a fixed trial order for ties.

Save all trial configurations and development results.

Detailed calibration implementation and baseline configurations must be maintained by Student 3 and approved before protocol lock.

## 8. Required Comparisons

| ID | Method |
|---|---|
| B0 | Uncalibrated classifier |
| B1 | Clean temperature scaling |
| B2 | Pooled temperature scaling |
| B3 | PTS-style logits-only calibration |
| B4 | Capacity-matched residual logits-only calibration |
| B5 | SMART or explicitly documented margin-only proxy |
| A1 | Quality-only calibration |
| A2 | Shuffled-quality QR-ATS |
| A3 | Base branch without residual |
| Proposed | QR-ATS |

All methods must use identical evaluation examples and frozen backbone checkpoints.

Use the same permitted fitting and development pools, except where a method explicitly requires a restricted subset, such as clean temperature scaling.

B4 must use the same two-stage training procedure and hyperparameter budget as QR-ATS.

Quality shuffling must use whole feature vectors, registered random seeds, and separate split/fold permutations without labels.

Retain permutation manifests.

Test-time shuffling is an offline diagnostic only.

## 9. Data Leakage Prevention

The following practices are prohibited:

- Training the backbone on calibration or test partitions.
- Selecting backbone checkpoints using calibration or test results.
- Fitting feature scalers on development or test examples.
- Fitting calibrators on development or test examples.
- Using held-out corruption families during fold fitting or development.
- Using test results to select architectures or hyperparameters.
- Joining caches using row position instead of stable example keys.
- Providing labels, corruption family, severity, source identifiers, or paired clean reference images as calibration inference features.

Programmatically verify partition membership, fold masks, source alignment, and cache integrity before optimization.

## 10. Evaluation Metrics

Primary metric:

- Negative log-likelihood (NLL), computed using stable log-softmax.

Secondary metrics:

- Expected calibration error (ECE), using 15 equal-width confidence bins.
- Multiclass Brier score, using summed squared probability errors.
- Classification accuracy.
- Inference latency.
- Trainable parameter count.

Positive scalar temperature scaling must preserve the original predicted class.

Report clean results, each corruption family, each severity level, the worst family, and macro held-out results.

## 11. Statistical Analysis

For each backbone seed, aggregate results equally over:

1. Severity levels.
2. Corruption types within each family.
3. Corruption families.

Report mean and sample standard deviation over the three backbone seeds.

Do not treat folds as independent backbone training seeds.

Use paired bootstrap confidence intervals for NLL differences:

- Resampling unit: original test source identifier.
- Number of original test IDs: 10,000.
- Bootstrap replicates: 2,000.
- Confidence level: 95%.

Preserve corresponding corruption conditions and backbone seeds during resampling.

Report that bootstrap intervals are conditional on the trained classifiers.

## 12. Hypothesis Decision Criteria

H1 is supported when the paired macro held-out NLL gain over B4 is positive and its confidence interval excludes zero.

H3 is supported when the paired macro held-out NLL gain over A2 is positive and its confidence interval excludes zero.

H2 is assessed through family-specific and severity-specific effect estimates and uncertainty.

Report mixed, negative, or null results without modifying the experimental protocol to obtain favorable outcomes.

Assess ECE and Brier score alongside NLL.

Clean guardrail:

The increase in clean NLL relative to B4 must not exceed 0.02 nats, averaging the four folds equally.

Report any guardrail violations.

Measure latency at batch sizes 1 and 512 using fixed hardware and warm-up runs.

## 13. Protocol Lock

Official test evaluation and test logit extraction must not begin until the protocol is approved and locked.

Before locking:

- Verify dataset and split manifests.
- Verify frozen backbone checkpoint hashes.
- Verify calibration fitting and development cache alignment.
- Verify held-out family exclusion.
- Freeze selected calibrator checkpoints and feature scalers.
- Finalize methods, seeds, trial budgets, metrics, and statistical analysis.
- Obtain approval from all four team members.

After approval, create the Git tag `protocol-lock` on the approved commit.

No test-informed tuning is permitted after locking.

Any changed protocol must be documented and treated as a separate exploratory experiment.

## 14. Reproducibility

Record:

- Git commit hashes.
- Dataset sources, versions, and checksums.
- Split manifest hash.
- Backbone and calibrator checkpoint hashes.
- Feature scaler and permutation manifests.
- Random seeds and experiment configurations.
- Python and dependency versions.
- Operating system, hardware, and CUDA version.
- Training and inference runtime.
- Run identifiers and development trial results.

Raw datasets, large caches, and checkpoints must remain outside Git.

Final tables and figures must be generated programmatically from recorded experimental outputs.

## 15. Change Log

| Version | Change | Status |
|---|---|---|
| 1.0-draft | Initial experimental protocol | Pending team review |

No experimental results have been produced under this protocol yet.

## Dataset Partition Implementation Record

Date: 2026-12-18

The planned CIFAR-10 stratified partitioning procedure has been implemented using the fixed split seed 2026.

The generated manifest contains 60,000 unique source identifiers covering the complete original CIFAR-10 dataset.

All planned split sizes and per-class counts were satisfied.

Independent validation confirmed:

- Zero duplicate source identifiers.
- Zero missing source identifiers.
- Zero cross-split overlaps.
- Correct original label alignment.
- Correct official test isolation.
- Successful manifest checksum verification.
- Reproducible generation within the configured environment.

Canonical manifest:

`manifests/split_ids.csv`

SHA256:

`a055613b77ac9ae9df31c6e37ac229ce3083797c0a2cefc3a696b04b9bf268b6`

No changes were made to the planned split sizes, model seeds, calibration methodology, hypotheses, or evaluation criteria.

No model training or evaluation was performed.

The experimental protocol remains unlocked pending completion of the required implementation and team approval gates.

### Data Pipeline Implementation Record — 2026-12-18

The clean CIFAR-10 data pipeline has been implemented and locally validated.

The original fixed stratified split manifest remains unchanged.

Normalization statistics were computed exclusively from the 40,000 classifier_train images, without augmentation or test-set information.

Random crop and horizontal flip are restricted to classifier_train.

Classifier validation and calibration partitions use deterministic preprocessing and the same fixed training-only normalization statistics.

The complete real-data audit processed 50,000 authorized images across 393 batches using seed 42 and CPU execution.

All authorized source IDs were observed exactly once. No cross-split source-ID overlaps, label mismatches, missing records, or invalid tensors were detected.

Official test image access was blocked during the data pipeline audit.

Same-seed training-batch reproducibility and deterministic evaluation ordering were verified in the local CPU environment.

The full automated regression suite passed 636 tests.

The data pipeline implementation is documented in `docs/data_pipeline.md`.

This implementation record does not modify the experimental hypotheses, partition assignments, registered model seeds, calibration objectives, or final evaluation protocol.

No classifier training or calibration experiments have been performed.

Protocol status remains unlocked, pending subsequent implementation, validation, and team approval.

## Backbone Implementation Record — 2026-12-18

The CIFAR-10-adapted ResNet-18 backbone has been implemented in `src/model.py` according to the planned architecture.

Implementation decisions:

- Random initialization without pretrained weights.
- A 3 × 3 first convolution with stride 1 and padding 1.
- Kaiming normal initialization for the replacement convolution.
- Removal of initial max pooling.
- Ten raw output logits.
- Explicit float32 input and output validation.
- Caller-controlled random seeds, device placement, and execution mode.

Local verification results:

- Total parameters: 11,173,962.
- Trainable parameters: 11,173,962.
- Gradient-receiving parameter tensors: 62 out of 62.
- Initialization reproducibility verified for seeds 42, 123, and 2026.
- Real data integration: 32 clean images and 32 valid logit records.
- Model test suite: 192 passed.
- Full project regression suite: 828 passed.

All verification was performed in the local CPU environment.

No optimizer updates, actual training runs, trained checkpoint generation, or official test model evaluation were performed.

All actual backbone training, including the two-epoch pilot and the full three-seed experiments, will be performed in a GPU-enabled Google Colab environment.

The planned scientific training configuration remains unchanged.

The GPU environment, pilot scheduler configuration, checkpoint persistence, and training resume behavior must be validated before full training.

Protocol status: Unlocked.

Team review and shared foundation approval remain pending.


### Backbone Training Pipeline Implementation — 2026-12-18

The backbone training and validation pipeline has
been implemented according to the planned protocol.

Implemented components include configuration validation,
CUDA execution policy, cross-entropy loss, SGD,
cosine annealing, sample-weighted epoch metrics,
checkpoint management and training orchestration.

The pilot uses seed 42 for two epochs while retaining
the 60-epoch cosine schedule.

Full experiments use seeds 42, 123 and 2026,
with 60 epochs per seed and fresh initialization.

The best checkpoint is selected using minimum
classifier validation NLL.

Epoch-boundary checkpoint resume is supported
as an implementation feature for Google Colab.

Local verification has passed. Actual GPU execution,
complete resume behavior and training performance
remain pending verification.

No official test evaluation has been performed.

The experimental protocol remains unlocked.
