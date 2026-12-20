# QR-ATS

**Quality-Residual Adaptive Temperature Scaling for reliable confidence calibration under unseen image corruptions.**

Working title: *Beyond Model Confidence: Investigating the Value of Image-Quality Information for Adaptive Calibration Under Unseen Corruptions.*

A classifier can stay highly confident when an image is blurred, noisy or badly exposed. This project tests whether six cheap image-quality measurements improve the calibration of a frozen CIFAR-10 classifier, beyond a strong logits-only calibrator, on corruption families that were never seen during calibration. The classifier is never retrained, and its predicted labels never change.

---

## Project status

| Stage | Owner | Status |
|---|---|---|
| Data splits, ResNet-18 backbones (3 seeds), clean logits | Student 1 | Completed |
| Corruption protocol, quality features, caches | Student 2 | Completed |
| QR-ATS, baselines B0–B5, ablations A1–A3 | Student 3 | Completed |
| Protocol lock, final evaluation, statistics, tables, figures | Student 4 | Completed |
| Paper writing | All | In progress |

Git tags:
- `protocol-lock`: the code and fitted calibrators frozen before any official test data was touched (commit `8b1aeac`).
- `final-results`: the commit that adds the final results and figures (commit `c7da388`).

---

## Research questions

| Question | Hypothesis |
|---|---|
| RQ1: Do quality features add value on unseen corruption families? | **H1:** QR-ATS lowers macro held-out NLL compared with a capacity-matched logits-only calibrator (B4). |
| RQ2: When do the benefits generalise or fail? | **H2:** Gains vary by family and severity, and are smaller or absent in some conditions. |
| RQ3: Is the improvement due to genuine quality information? | **H3:** Real quality features beat the identical model trained with shuffled quality features (A2). |

---

## What was done

### 1. Data and backbones (Student 1)
- CIFAR-10 was split with class stratification (split seed 2026): 40,000 classifier train, 5,000 classifier validation, 4,000 calibrator fit, 1,000 calibrator development, and the official 10,000 test images.
- A CIFAR-adapted ResNet-18 was trained from scratch for 60 epochs with seeds 42, 123 and 2026. The checkpoint with the lowest validation NLL was kept and frozen.

| Backbone metric | Mean ± SD (3 seeds) |
|---|---|
| Validation accuracy (%) | 94.1533 ± 0.2043 |
| Validation NLL | 0.224789 ± 0.012865 |

### 2. Corruptions and quality features (Student 2)
- Every calibrator fit and development image was used once clean and once per corruption type (15 types in 4 families). That gives **80,000 rows**. Severities 1–5 were assigned by a seeded permutation within each class and type.
- The corruption functions were adapted from the CIFAR-10-C code of Hendrycks & Dietterich (2019). Each image gets its own deterministic seed derived from its key.
- **Six quality features** were computed from raw pixels: brightness, contrast, sharpness (log Laplacian variance), noise (median-filter residual), clipping fraction and 8×8 blockiness.
- The official **CIFAR-10-C** arrays were downloaded and checked (archive MD5, per-file shapes, label alignment with the test set). They were used only for the final test.

### 3. Calibration methods (Student 3)
QR-ATS learns one temperature per image:

```
l = 13 logit-summary features (sorted centred logits, top-2 gap, max prob, entropy)
q = 6 quality features
T(x)  = 0.1 + 9.9 · sigmoid( a(l) + 2·tanh(b(l, q)) )
p_cal = softmax(z / T(x))
```

The base branch `a(l)` is trained first and then frozen. The residual `b(l, q)` adds a bounded, quality-aware correction. Because T > 0, the predicted class never changes.

| Method | Description | Params |
|---|---|---|
| B0 | Raw logits (T = 1) | 0 |
| B1 | Scalar temperature, clean fit data only | 1 |
| B2 | Scalar temperature, clean + seen families | 1 |
| B3 | PTS-style adaptive T from logits (adapted, not an exact reproduction) | 811 |
| B4 | Matched residual on logits only (main comparison) | 812 |
| B5 | Margin-only scaling (**proxy** for SMART, not the authors' code) | 49 |
| A1 | Quality features only | 817 |
| A2 | QR-ATS with shuffled quality features | 818 |
| A3 | Base branch only (no residual) | 481 |
| **QR-ATS** | Base + joint quality residual (proposed) | 818 |

- **Four leave-one-family-out folds:** noise, blur, weather, digital. In each fold the calibrator saw only clean data and the other three families.
- All adaptive methods had the same rows, sample weights (clean 20%, each seen family 80%/3) and a four-trial hyperparameter budget. Selection used weighted development NLL only.
- In total: 10 methods × 3 seeds × 4 folds were fitted. Every trial is logged in `results/tuning_log.csv`.

### 4. Protocol lock and final evaluation (Student 4)
- Before any test access, `scripts/lock_protocol.py` hashed the split manifest, configs, fit/dev caches and all fitted calibrators (166 files). Test loading code refuses to run if any of these change.
- The final evaluation was run **once**, on 760,000 test rows per seed (clean test + 15 types × 5 severities).
- Audit checks passed: for every method, probabilities sum to 1 and the predicted class is identical to the raw classifier.
- Metrics: NLL (primary), 15-bin ECE, Brier score and accuracy. Results were averaged over severities, then types, then families equally ("macro"), and reported as mean ± SD over the 3 seeds.
- Uncertainty: a paired bootstrap that resamples the 10,000 test images (2,000 replicates).

### Compute (Google Colab, Tesla T4)

| Step | Time |
|---|---|
| Generate 80,000 corrupted fit/dev images | ~2.2 min |
| Fit/dev logits, 3 seeds | ~1 min |
| Train all calibrators (120 seed × fold × method fits) | ~29 min |
| Test logits, 3 seeds × 760,000 images | ~8.5 min |
| Final evaluation | < 1 min |

---

## Results

### Main results (unseen families, mean ± SD over 3 seeds)

| Method | Macro NLL ↓ | Macro ECE ↓ | Macro Brier ↓ | Accuracy | Clean NLL ↓ | Clean ECE ↓ | Worst-family NLL ↓ |
|---|---|---|---|---|---|---|---|
| B0 raw | 1.4954 ± 0.0490 | 0.2031 ± 0.0044 | 0.4844 ± 0.0101 | 0.7039 | 0.2348 ± 0.0045 | 0.0344 ± 0.0009 | 2.6557 ± 0.0895 |
| B1 clean TS | 1.0911 ± 0.0235 | 0.1391 ± 0.0017 | 0.4410 ± 0.0072 | 0.7039 | 0.1980 ± 0.0032 | 0.0097 ± 0.0008 | 1.8760 ± 0.0377 |
| B2 pooled TS | 0.9764 ± 0.0231 | 0.0980 ± 0.0027 | 0.4150 ± 0.0073 | 0.7039 | 0.2508 ± 0.0063 | 0.0712 ± 0.0049 | 1.5938 ± 0.0402 |
| B3 PTS-style | 0.9527 ± 0.0235 | 0.0813 ± 0.0071 | 0.4080 ± 0.0076 | 0.7039 | 0.2216 ± 0.0054 | 0.0423 ± 0.0050 | 1.5463 ± 0.0640 |
| B4 matched logits-only | 0.9513 ± 0.0239 | 0.0807 ± 0.0075 | 0.4077 ± 0.0078 | 0.7039 | 0.2219 ± 0.0048 | 0.0429 ± 0.0040 | 1.5410 ± 0.0627 |
| B5 margin-only (proxy) | 0.9698 ± 0.0187 | 0.0902 ± 0.0038 | 0.4127 ± 0.0068 | 0.7039 | 0.2373 ± 0.0059 | 0.0567 ± 0.0039 | 1.5803 ± 0.0335 |
| A1 quality only | 0.9553 ± 0.0273 | 0.0736 ± 0.0030 | 0.4102 ± 0.0090 | 0.7039 | 0.2136 ± 0.0051 | 0.0241 ± 0.0042 | 1.5305 ± 0.0541 |
| A2 shuffled quality | 0.9521 ± 0.0244 | 0.0809 ± 0.0069 | 0.4078 ± 0.0079 | 0.7039 | 0.2223 ± 0.0047 | 0.0433 ± 0.0038 | 1.5450 ± 0.0639 |
| A3 no residual | 0.9515 ± 0.0244 | 0.0808 ± 0.0079 | 0.4075 ± 0.0079 | 0.7039 | 0.2221 ± 0.0048 | 0.0432 ± 0.0042 | 1.5424 ± 0.0667 |
| **QR-ATS** | **0.9386 ± 0.0266** | **0.0659 ± 0.0067** | **0.4046 ± 0.0084** | 0.7039 | 0.2043 ± 0.0031 | 0.0189 ± 0.0017 | **1.5088 ± 0.0774** |

Accuracy is identical for all methods (70.39% on held-out corruptions), as required.

### Hypothesis tests (paired bootstrap, 95% CI)

| Test | ΔNLL (baseline − QR-ATS) | 95% CI | Verdict |
|---|---|---|---|
| H1: QR-ATS vs B4 | **+0.0127** | [0.0116, 0.0138] | Supported |
| H3: QR-ATS vs A2 (shuffled q) | **+0.0134** | [0.0123, 0.0145] | Supported |
| Clean guardrail (QR-ATS − B4 clean NLL ≤ 0.02) | −0.0176 | — | Passed (clean NLL improved) |

The gain over B4 is positive for every seed: 0.0097 (seed 42), 0.0135 (seed 123) and 0.0150 (seed 2026).

### Per-family held-out NLL (mean ± SD over 3 seeds)

| Method | Noise | Blur | Weather | Digital |
|---|---|---|---|---|
| B4 matched logits-only | 1.5410 ± 0.0627 | 0.9690 ± 0.0278 | 0.5649 ± 0.0122 | 0.7304 ± 0.0251 |
| A2 shuffled quality | 1.5450 ± 0.0639 | 0.9680 ± 0.0278 | 0.5647 ± 0.0105 | 0.7304 ± 0.0257 |
| **QR-ATS** | **1.5088 ± 0.0774** | **0.9669 ± 0.0286** | **0.5504 ± 0.0108** | **0.7283 ± 0.0236** |
| Gain vs B4 | +0.032 | +0.002 | +0.015 | +0.002 |

All four family-level bootstrap intervals are above zero. However, the size of the gain differs a lot: most of it comes from noise and weather, while the gains on blur and digital are very small.

### Where QR-ATS helps and where it fails (H2)

![NLL gain heatmap](figures/heatmap_delta_nll_vs_b4.png)

Rule-based cases (the two largest gains and the two largest losses vs B4, by condition):

| Condition | NLL B4 | NLL QR-ATS | Gain |
|---|---|---|---|
| impulse noise, severity 5 | 2.566 | 2.255 | **+0.311** |
| impulse noise, severity 4 | 1.932 | 1.826 | **+0.106** |
| pixelate, severity 4 | 1.172 | 1.237 | −0.065 |
| pixelate, severity 5 | 1.825 | 2.070 | **−0.245** |

- At **low severities (1–3)**, QR-ATS gives small, consistent gains across most corruption types.
- At **high severities**, results split. QR-ATS gains strongly on impulse noise, but loses on pixelate and slightly on high-severity glass, motion and zoom blur.
- Possible explanation (to be tested, not a claim): pixelation creates sharp block edges, so the sharpness feature may suggest a "clean" image and lead to a temperature that is too low. Impulse noise is easy for the median-filter noise feature to detect.

So H2 holds: gains are consistent in sign at family level but clearly heterogeneous across corruption types and severities.

### Latency (Tesla T4; quality features on CPU)

| Batch | Quality features | Calibrator | Backbone | Full pipeline |
|---|---|---|---|---|
| 1 | 0.56 ms | 0.89 ms | 3.68 ms | 4.02 ms |
| 512 | 109 ms | 0.95 ms | 101 ms | 115 ms |

QR-ATS adds roughly 9% (batch 1) to 13% (batch 512) to inference time.

### Other figures
- `figures/severity_curves.png`: macro NLL vs severity
- `figures/reliability.png`: reliability diagrams for B0, B4 and QR-ATS
- `figures/family_bars.png`: per-family NLL
- `figures/temperature_by_severity.png`: mean temperature vs severity
- `figures/degradation_examples.png`, `figures/quality_by_family.png`: Student 2 data checks

---

## Interpretation

- Image-quality features add a **small but consistent** improvement over a strong, capacity-matched logits-only calibrator on unseen corruption families: about 1.3% lower NLL and about 18% lower ECE.
- The improvement disappears when the quality vectors are shuffled (A2 ≈ B4 ≈ A3). This means it comes from genuine quality information, not from extra parameters.
- The gains are uneven. They are concentrated in noise and weather, and some high-severity conditions (pixelate, strong blur) get worse.
- These are associations measured under a fixed protocol. They are not causal claims.

## Limitations

- One dataset (CIFAR-10 / CIFAR-10-C) and one backbone architecture. Three backbone seeds only. The bootstrap CI is conditional on the trained models.
- B5 is a margin-only proxy, not the official SMART implementation. B3 is a PTS-style adaptation, not an exact reproduction.
- Calibrator fit/dev corruptions were generated with adapted code. Motion blur and snow use a NumPy re-implementation of ImageMagick's motion blur, so they are close to, but not bit-identical with, CIFAR-10-C. The final test uses the official arrays.
- The quality features are hand-crafted degradation descriptors. They can be misleading for some corruptions (e.g. pixelate).

---

## Data and artifacts

| Resource | Link |
|---|---|
| Google Drive backup (fit/dev and test logits, quality caches, fitted calibrators, results, figures) | [QR-ATS Drive folder](https://drive.google.com/drive/folders/1gbWGkvZmS4RA1ZuTKi_vLO7GQclLAlF_?usp=sharing) |
| Trained backbone checkpoints | [Kaggle: qr-ats-trained-checkpoints](https://www.kaggle.com/datasets/malii21/qr-ats-trained-checkpoints) |
| Clean logit cache (Student 1) | [Kaggle: qr-ats-s1-clean-logits](https://www.kaggle.com/datasets/malii21/qr-ats-s1-clean-logits) |
| CIFAR-10-C | [Zenodo record 2535967](https://zenodo.org/records/2535967) (CC BY 4.0) |

Large files (`artifacts/`, `*.npz`) are not stored in Git.

---

## Repository structure

```
src/
  data.py, model.py, train.py, checkpoint.py, contracts.py ...   Student 1
  corruptions.py, quality.py, build_cache.py, cache_io.py        Student 2
  calibration.py, baselines.py, train_calibrators.py             Student 3
  metrics.py, evaluate.py, analysis.py, protocol.py, test_access.py   Student 4
scripts/
  download_cifar10.py, train_backbone.py, extract_logits.py      Student 1
  extract_condition_logits.py, download_cifar10c.py, make_quality_report.py
  lock_protocol.py, make_tables.py, make_figures.py, measure_latency.py
configs/     backbone.yaml, corruptions.yaml, calibration.yaml, folds.yaml
manifests/   split IDs, class map, normalisation, dataset metadata
tests/       unit tests for every component
notebooks/   QR_ATS_pipeline.ipynb (GPU), QR_ATS_pipeline_CPU.ipynb, QR_ATS_pipeline_run.ipynb (executed)
results/     all tables, CIs, decisions, audit, tuning log, protocol lock
figures/     all figures
docs/        protocol, interfaces, per-student documentation
```

Detailed documentation: [Student 1 handoff](docs/s1_handoff.md) · [Corruptions and quality](docs/corruptions_quality.md) · [Calibration](docs/calibration.md) · [Evaluation](docs/evaluation.md) · [Interfaces](docs/interfaces.md) · [Protocol](docs/protocol.md)

---

## How to reproduce

The easiest way is to open `notebooks/QR_ATS_pipeline.ipynb` in Google Colab (GPU runtime) and run the cells in order. The same steps from a terminal, run at the repository root:

```bash
pip install imagecorruptions tabulate
python -m pytest -q tests/test_corruptions.py tests/test_quality.py tests/test_calibration.py tests/test_metrics.py tests/test_protocol.py

# Data and backbone checkpoints
python -m scripts.download_cifar10
CKPT=/path/to/qr-ats-trained-checkpoints

# Student 2: corrupted fit/dev images and quality features
python -m src.build_cache --stage calib-images --workers 2
python -m src.build_cache --stage calib-quality
python -m scripts.make_quality_report

# Fit/dev logits and Student 3 calibrator training
python -m scripts.extract_condition_logits --set calib --checkpoint-root $CKPT
python -m src.train_calibrators

# Protocol lock (gate G3)
python -m scripts.lock_protocol --note "approved by all members"

# Official test data (works only after the lock)
python -m scripts.download_cifar10c
python -m src.build_cache --stage test-quality
python -m scripts.extract_condition_logits --set test --checkpoint-root $CKPT

# Student 4: final evaluation (run once), tables, figures, latency
python -m src.evaluate
python -m scripts.make_tables
python -m scripts.make_figures
python -m scripts.measure_latency --checkpoint-root $CKPT
```

## Acknowledgements

Corruption functions adapted from Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* (ICLR 2019), Apache-2.0. Frost images from the `imagecorruptions` package (Apache-2.0).
