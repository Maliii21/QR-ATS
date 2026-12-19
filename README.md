# QR-ATS

Quality-Residual Adaptive Temperature Scaling for Reliable Confidence Calibration Under Unseen Image Corruptions.

## Student 1 Deliverables

- [S1 Handoff Documentation](docs/s1_handoff.md)
- [Backbone Results](S1_RESULTS/backbone_results.csv)
- [Training Summary](S1_RESULTS/backbone_summary.csv)
- [Training Curves](S1_RESULTS/backbone_training_curves.png)
- [Logit Extraction Script](scripts/extract_logits.py)

## Backbone Results

Three ResNet-18 models were trained for 60 epochs using seeds 42, 123, and 2026.

| Metric | Mean ± SD |
|---|---|
| Validation Accuracy (%) | 94.1533 ± 0.2043 |
| Validation NLL | 0.224789 ± 0.012865 |

## External Artifacts

- [Trained Checkpoints](https://www.kaggle.com/datasets/malii21/qr-ats-trained-checkpoints)
- [Clean Logit Cache](https://www.kaggle.com/datasets/malii21/qr-ats-s1-clean-logits)

## Project Status

- Backbone training: Completed.
- Clean calibration logit extraction: Completed.
- Training results and documentation: Completed.
- Standalone extraction script: Functional test passed using seed 42 and 1,000 calibrator_dev images on CUDA.
- Corrupted logit extraction: Pending S2 integration.

## Important Notes

Only `calibrator_fit` and `calibrator_dev` are intended for calibration development.

The `classifier_train` logit cache contains augmented training inputs and must not be treated as canonical clean-image logits.

No official test-set model inference or evaluation has been performed.