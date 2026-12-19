# Student 1 – Backbone and Data Handoff

## Completed Work

- CIFAR-10 dataset preparation and stratified splitting.
- Training-only normalization and augmentation.
- Reproducible data loading and shared technical contracts.
- CIFAR-adapted ResNet-18 implementation.
- Backbone training for seeds 42, 123, and 2026.
- Frozen checkpoint verification.
- Clean logit extraction and cache integrity verification.
- Training curves and validation statistics.

## Backbone Results

All three backbones completed 60 training epochs. Checkpoints were selected using minimum validation NLL.

| Metric | Mean ± Sample SD |
|---|---|
| Validation Accuracy (%) | 94.153333 ± 0.204287 |
| Validation NLL | 0.224789 ± 0.012865 |

## External Artifacts

Trained checkpoints:
https://www.kaggle.com/datasets/malii21/qr-ats-trained-checkpoints

Logit cache:
https://www.kaggle.com/datasets/malii21/qr-ats-s1-clean-logits

Training results and curves are stored in `S1_RESULTS/`.

## Logit Cache Usage

The uploaded cache contains 150,000 records across three seeds and four splits.

Only `calibrator_fit` and `calibrator_dev` should be used for calibration development. Together, these contain 15,000 clean logit records across the three seeds.

The `classifier_train` cache was generated with training augmentation and must not be treated as canonical clean-image logits.

The `classifier_val` cache is reserved for backbone diagnostics.

## Extraction Script

The reusable clean extraction entry point is `scripts/extract_logits.py`.

Usage information:

`python -m scripts.extract_logits --help`

The CLI and imports have been verified. The standalone extraction script passed a functional test using seed 42 and 1,000 calibrator_dev images on CUDA.

## Reproducibility Notes

- Seed 2026 resumed from epoch 38 following a runtime interruption.
- The cuDNN version changed from 92900 to 92400 during recovery.
- Bitwise equivalence to uninterrupted training is not guaranteed.
- Logit extraction used frozen models in evaluation mode.
- No official test-set model inference or evaluation was performed.

## Remaining Integration Work

- Agree on the corrupted-image input format with S2.
- Extend the extraction script to support corrupted images.
- Extract corrupted calibration logits.
- Align logits and quality features using shared record keys.
- Complete team review and protocol locking.

**Status:** Backbone training and clean calibration cache completed. Corrupted-data integration pending.