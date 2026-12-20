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
- Corrupted logit extraction: implemented (`scripts/extract_condition_logits.py`).
- S2 corruptions/quality, S3 calibration, S4 evaluation: implemented (see below).

## Important Notes

Only `calibrator_fit` and `calibrator_dev` are intended for calibration development.

The `classifier_train` logit cache contains augmented training inputs and must not be treated as canonical clean-image logits.

No official test-set model inference or evaluation has been performed.
## Student 2 — Corruptions and Quality
- [Docs](docs/corruptions_quality.md) · `src/corruptions.py`, `src/quality.py`, `src/build_cache.py`, `src/cache_io.py`, `configs/corruptions.yaml`

## Student 3 — Calibration
- [Docs](docs/calibration.md) · `src/calibration.py`, `src/baselines.py`, `src/train_calibrators.py`, `configs/calibration.yaml`, `configs/folds.yaml`

## Student 4 — Evaluation
- [Docs](docs/evaluation.md) · `src/metrics.py`, `src/evaluate.py`, `src/analysis.py`, `scripts/make_tables.py`, `scripts/make_figures.py`

## How to run (full pipeline)

Run every command from the repository root. A GPU is only needed for logit extraction.
In Colab, use `notebooks/QR_ATS_pipeline.ipynb` or put `!` before each command.

```bash
# 0. Setup (local: conda env from environment.yml; Colab: torch is preinstalled)
pip install imagecorruptions tabulate
python -m pytest -q tests/test_corruptions.py tests/test_quality.py tests/test_calibration.py tests/test_metrics.py

# 1. Data and S1 checkpoints
python -m scripts.download_cifar10
#    download the checkpoints from Kaggle (malii21/qr-ats-trained-checkpoints); set CKPT to that folder
CKPT=/path/to/qr-ats-trained-checkpoints

# 2. Student 2: corrupted fit/dev images (80,000 rows) and quality features
python -m src.build_cache --stage calib-images --workers 2
python -m src.build_cache --stage calib-quality
python -m scripts.make_quality_report

# 3. Logits for the 80,000 fit/dev rows, 3 seeds (GPU)
python -m scripts.extract_condition_logits --set calib --checkpoint-root $CKPT

# 4. Student 3: fit all 10 methods x 3 seeds x 4 folds (fit/dev only)
python -m src.train_calibrators

# 5. Gate G3: lock the protocol (after team approval), then tag it
python -m scripts.lock_protocol --note "approved by all members"
git add results/protocol_lock.json results/tuning_log.csv && git commit -m "Protocol lock" && git tag protocol-lock

# 6. Official test data (only works after the lock)
python -m scripts.download_cifar10c
python -m src.build_cache --stage test-quality
python -m scripts.extract_condition_logits --set test --checkpoint-root $CKPT

# 7. Student 4: final evaluation (run once), tables, figures, latency
python -m src.evaluate
python -m scripts.make_tables
python -m scripts.make_figures
python -m scripts.measure_latency --checkpoint-root $CKPT
```

Outputs: `results/` (tables, CIs, decisions, audit), `figures/`, `fitted_models/`. Large files stay in `artifacts/` (ignored by Git).
