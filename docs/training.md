
# Backbone Training Pipeline

## 1. Objective

Train a CIFAR-10 adapted ResNet-18 classifier
for the QR-ATS calibration experiments.

The classifier is trained on clean images only.
The trained backbone will be frozen before
calibration and logits extraction.

## 2. Experimental Configuration

| Parameter | Value |
|---|---|
| Architecture | CIFAR-adapted ResNet-18 |
| Pretrained weights | None |
| Training samples | 40000 |
| Validation samples | 5000 |
| Model seeds | 42, 123, 2026 |
| Full training epochs | 60 |
| Batch size | 128 |
| Loss | Cross-Entropy |
| Optimizer | SGD |
| Learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |
| Scheduler | CosineAnnealingLR |
| Scheduler T_max | 60 |
| Minimum learning rate | 0 |
| Checkpoint selection | Minimum validation NLL |

## 3. Implementation

- `src/training_config.py`: experiment configuration.
- `src/training_runtime.py`: CUDA execution policy.
- `src/optimization.py`: loss, optimizer and scheduler.
- `src/train.py`: training, validation and metrics.
- `src/checkpoint.py`: checkpoint saving and restoration.
- `scripts/train_backbone.py`: training orchestration.

## 4. Training Protocol

Training uses classifier_train exclusively.

Checkpoint selection uses classifier_val exclusively.

Calibration and official test partitions are excluded
from classifier training and checkpoint selection.

Epoch loss and NLL are aggregated by sample count.
Accuracy is reported as a fraction between zero and one.

The learning rate scheduler advances once after
each completed epoch.

## 5. Execution Environment

Actual backbone training must run on a GPU-enabled
Google Colab runtime.

CPU fallback is disabled.

Local CPU execution is restricted to development,
automated tests and smoke checks.

GPU environment versions and hardware information
will be recorded during actual training.

## 6. Pilot Experiment

- Run ID: pilot_seed_42
- Seed: 42
- Epochs: 2
- Scheduler T_max: 60

The pilot verifies the training pipeline.
Pilot results are excluded from final research results.

## 7. Full Experiments

| Run ID | Seed | Epochs |
|---|---|---|
| full_seed_42 | 42 | 60 |
| full_seed_123 | 123 | 60 |
| full_seed_2026 | 2026 | 60 |

Each full experiment starts from a fresh initialization.

## 8. Training Outputs

Each run has an independent output directory containing:

- checkpoints/best.pt
- checkpoints/last.pt
- backbone_logs.csv
- run_metadata.json

The best checkpoint is selected using the lowest
validation NLL.

The latest checkpoint supports epoch-boundary resume.

Checkpoint files are stored outside Git.

## 9. Local Verification

Verified on 2026-12-18:

- Training configuration tests: 168 passed.
- GPU runtime tests: 60 passed.
- Optimization tests: 177 passed.
- Regression suite before final training integration:
  1233 passed.
- Sample-weighted metrics smoke test: passed.
- Checkpoint saving and weight restoration: passed.
- Frozen model smoke test: passed.
- PyTorch RNG restoration smoke test: passed.
- Training script syntax check: passed.
- Command-line interface check: passed.
- CPU training protection: passed.

## 10. Pending Verification

- Actual CUDA execution.
- Complete training and validation epochs.
- Actual learning rate scheduler progression.
- Best checkpoint selection during training.
- Full checkpoint resume verification.
- Checkpoint consistency after interrupted writes.
- GPU environment compatibility.

## 11. Current Status

Training pipeline implemented.

Local smoke checks completed.

GPU pilot and full training have not started.

No research performance results are reported yet.
