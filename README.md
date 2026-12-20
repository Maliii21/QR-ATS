# QR-ATS: Can Image Quality Make a Classifier Honest About Its Confidence?

**Quality-Residual Adaptive Temperature Scaling for reliable confidence calibration under unseen image corruptions**

*Working title: Beyond Model Confidence: Investigating the Value of Image-Quality Information for Adaptive Calibration Under Unseen Corruptions*

---

## The problem

Imagine a classifier that looks at a photo and says, *"This is a cat, and I am 98% sure."* On a clean photo, that confidence is usually deserved. But blur the photo, add noise, or cover it with fog, and the same model will often still say *"98% sure"*, even though it is now wrong far more often.

That gap between **how confident a model is** and **how often it is actually right** is called *miscalibration*. It matters wherever predictions feed into decisions: a model that knows when it might be wrong is far safer than one that is always certain.

A standard fix is **temperature scaling**: divide the model's raw scores (logits) by a temperature T before the softmax. If T > 1, the probabilities become softer and less confident. Modern methods go further and learn a *different* temperature for every image, using only the model's own logits.

But logits only tell you what the model *thinks*. They do not tell you what the image *looks like*. So we asked:

> **If we also tell the calibrator how degraded the image is (blurry, noisy, dark, blocky), does it calibrate better on kinds of corruption it has never seen before?**

---

## Our idea: QR-ATS

QR-ATS keeps the classifier completely frozen and only learns *how confident it should be*.

1. **Look at the logits.** From the model's 10 raw scores we compute 13 summary numbers (`l`): the sorted scores, the gap between the top two, the top probability and the entropy.
2. **Look at the image.** From the raw pixels we compute 6 cheap quality measurements (`q`): brightness, contrast, sharpness, noise, clipping and blockiness.
3. **Predict a temperature in two steps.** A small *base* network predicts a temperature from the logits alone. A second, even smaller *residual* network then adds a **bounded correction** that is allowed to use the quality features.

```
T(x)  = 0.1 + 9.9 · sigmoid( a(l) + 2·tanh(b(l, q)) )
p_cal = softmax( z / T(x) )
```

The residual design is deliberate. It makes the extra value of quality information **measurable**: we can compare QR-ATS directly with the same model without quality features. And because T is always positive, **the predicted class never changes**. Only the confidence does.

We do **not** claim this is the first quality-aware calibration method. Our question is narrower and empirical: *how much do explicit quality cues add on top of a strong logits-only calibrator, under completely unseen corruption families?*

### Research questions

| Question | Hypothesis |
|---|---|
| **RQ1:** Do quality features add value on unseen corruption families? | **H1:** QR-ATS lowers held-out NLL compared with a capacity-matched logits-only calibrator. |
| **RQ2:** When do the benefits generalise, and when do they fail? | **H2:** Gains vary across families and severities, with smaller or absent gains in some conditions. |
| **RQ3:** Is the improvement really due to quality information? | **H3:** Real quality features beat the identical model trained on shuffled quality features. |

---

## The team

The work was split into four connected packages. Each student owned one stage and handed a tested, documented interface to the next.

| Student | Role | What they delivered |
|---|---|---|
| **Student 1** | Data and backbone | Fixed data splits, three trained ResNet-18 classifiers, frozen checkpoints and logit extraction |
| **Student 2** | Corruptions and image quality | The corruption protocol, 80,000 corrupted calibration images, the six quality features and the official CIFAR-10-C loader |
| **Student 3** | Calibration methods | QR-ATS, five baselines and three ablations, trained fairly across every seed and fold |
| **Student 4** | Evaluation and analysis | The protocol lock, the single final evaluation, metrics, statistics, tables and figures |

All four agreed on a shared data contract first (`docs/interfaces.md`), so everyone could work in parallel: every image, logit vector and quality vector is identified by the same key, `(source_id, corruption_type, severity)`, and records are always joined by key, never by row order.

---

## Chapter 1: Building the classifier (Student 1)

We used **CIFAR-10**: 60,000 small colour images in 10 classes. The official training images were split once, with a fixed seed (2026), into separate parts that never overlap:

| Part | Images | Used for |
|---|---|---|
| Classifier train | 40,000 | Training the classifier |
| Classifier validation | 5,000 | Choosing the best classifier checkpoint |
| Calibrator fit | 4,000 | Training the calibrators |
| Calibrator development | 1,000 | Choosing calibrator settings |
| Official test | 10,000 | **Final evaluation only** |

A CIFAR-adapted **ResNet-18** was trained from scratch for 60 epochs, three times, with seeds **42, 123 and 2026**. For each seed we kept the checkpoint with the lowest validation NLL and froze it. From that point on, the classifiers never changed.

| Backbone | Mean ± SD over 3 seeds |
|---|---|
| Validation accuracy | 94.15% ± 0.20 |
| Validation NLL | 0.2248 ± 0.0129 |

![Backbone training curves](S1_RESULTS/backbone_training_curves.png)

*Training curves of the three ResNet-18 backbones.*

---

## Chapter 2: Breaking the images on purpose (Student 2)

To learn how confidence should change under degradation, the calibrators need degraded images. We used the 15 corruption types of the **CIFAR-10-C** benchmark, grouped into four families:

| Family | Corruption types |
|---|---|
| Noise | Gaussian, shot, impulse |
| Blur | Defocus, glass, motion, zoom |
| Weather | Snow, frost, fog, brightness |
| Digital | Contrast, elastic transform, pixelate, JPEG |

**For training the calibrators**, we generated our own corrupted copies of the 5,000 calibrator images: one clean copy plus one copy per corruption type, giving **80,000 images**. Severities 1–5 were spread evenly using a seeded permutation, and every image has its own deterministic random seed, so any single image can be regenerated exactly. The corruption code was adapted from the original CIFAR-10-C code (Hendrycks & Dietterich, 2019).

**For the final test**, we never generated anything. We downloaded the official, published CIFAR-10-C arrays and checked them against their checksum and against the test labels.

![Examples of every corruption at severities 1 to 5](figures/degradation_examples.png)

*One calibration image under each corruption type, from clean (left) to severity 5 (right).*

Next, we measured each image with **six simple quality features**, computed from the raw pixels before any normalisation:

| Feature | What it measures |
|---|---|
| Brightness | Average grey level |
| Contrast | Spread of grey levels |
| Sharpness | Strength of edges (log variance of the Laplacian) |
| Noise | How much pixels differ from their local median |
| Clipping | Fraction of nearly black or nearly white pixels |
| Blockiness | Extra edges on an 8×8 grid, as left by JPEG |

These features describe *how degraded* an image looks. They know nothing about the label, the corruption type or the severity, and they are not a direct measure of whether the prediction is correct. Computing them costs about 0.25 ms per image on a CPU.

![Quality features by corruption family](figures/quality_by_family.png)

*Distribution of each quality feature for clean images and for each corruption family (calibration data only).*

---

## Chapter 3: Teaching the calibrators (Student 3)

### A fair test on unseen corruptions

The central rule of the study is that **the corruptions used for testing must be completely new to the calibrator**. So we used four **leave-one-family-out folds**. In the *noise* fold, for example, the calibrator trains only on clean images plus blur, weather and digital corruptions, and is then tested on every noise corruption at every severity. We repeated this for all four families and all three classifiers: **12 seed-fold combinations**.

### The contenders

QR-ATS was compared with five baselines and three ablations. The most important comparisons are **B4**, which has the same design and almost the same number of parameters but sees no quality features, and **A2**, which is QR-ATS itself trained on shuffled quality features.

| Method | What it does | Parameters |
|---|---|---|
| B0 | No calibration (T = 1) | 0 |
| B1 | One temperature, fitted on clean images only | 1 |
| B2 | One temperature, fitted on clean + seen corruptions | 1 |
| B3 | Per-image temperature from logits (PTS-style) | 811 |
| **B4** | **Same two-step design as QR-ATS, logits only** | **812** |
| B5 | Per-image temperature from the top-2 margin (SMART proxy) | 49 |
| A1 | Per-image temperature from quality features only | 817 |
| **A2** | **QR-ATS with shuffled quality features** | **818** |
| A3 | QR-ATS base only, no residual | 481 |
| **QR-ATS** | **Logit base + quality-aware residual** | **818** |

Every adaptive method got the same data, the same sample weights (clean 20%, each seen family 80%/3) and the same four-trial tuning budget. Settings were chosen **only** on the development images. In total, **120 calibrators** were trained (10 methods × 3 seeds × 4 folds), and every tuning trial is recorded in `results/tuning_log.csv`.

On the development data, QR-ATS had the lowest NLL in all 12 seed-fold combinations. That was encouraging, but development data contains only *seen* corruption families. The real question was still open.

---

## Chapter 4: The moment of truth (Student 4)

### Locking the protocol first

Before anyone looked at test data, we **locked the protocol**. A script recorded fingerprints (SHA-256 hashes) of 166 files: the data split, every configuration, the calibration data and all 120 fitted calibrators. The code that loads test data refuses to run if even one of these files has changed. This guarantees that no result below influenced any design choice. The locked state is tagged in Git as `protocol-lock`.

### One evaluation, no second chances

The final evaluation was run **once**, on **760,000 test images per classifier** (the clean test set plus 15 corruption types × 5 severities). Automatic checks confirmed that, for every method and every image, the probabilities sum to 1 and the predicted class is identical to the original classifier's.

We report:
- **NLL** (primary metric): heavily punishes confident mistakes.
- **ECE**: the gap between confidence and accuracy, using 15 confidence bins.
- **Brier score** and **accuracy**.

Results are averaged over severities, then corruption types, then the four families equally (the *macro* score), and reported as mean ± SD over the three classifiers. Uncertainty comes from a **paired bootstrap** that resamples the 10,000 test images 2,000 times.

---

## What we found

### 1. Quality features help, a little but reliably (H1 ✔)

On corruption families the calibrator had never seen, QR-ATS achieved the best NLL, per-condition ECE, Brier score and worst-family NLL of all ten methods.

| Method | Macro NLL ↓ | Macro ECE* ↓ | Macro Brier ↓ | Clean NLL ↓ | Clean ECE ↓ | Worst-family NLL ↓ |
|---|---|---|---|---|---|---|
| B0 raw | 1.4954 ± 0.0490 | 0.2031 ± 0.0044 | 0.4844 ± 0.0101 | 0.2348 ± 0.0045 | 0.0344 ± 0.0009 | 2.6557 ± 0.0895 |
| B1 clean TS | 1.0911 ± 0.0235 | 0.1391 ± 0.0017 | 0.4410 ± 0.0072 | **0.1980 ± 0.0032** | **0.0097 ± 0.0008** | 1.8760 ± 0.0377 |
| B2 pooled TS | 0.9764 ± 0.0231 | 0.0980 ± 0.0027 | 0.4150 ± 0.0073 | 0.2508 ± 0.0063 | 0.0712 ± 0.0049 | 1.5938 ± 0.0402 |
| B3 PTS-style | 0.9527 ± 0.0235 | 0.0813 ± 0.0071 | 0.4080 ± 0.0076 | 0.2216 ± 0.0054 | 0.0423 ± 0.0050 | 1.5463 ± 0.0640 |
| B4 logits-only | 0.9513 ± 0.0239 | 0.0807 ± 0.0075 | 0.4077 ± 0.0078 | 0.2219 ± 0.0048 | 0.0429 ± 0.0040 | 1.5410 ± 0.0627 |
| B5 margin (proxy) | 0.9698 ± 0.0187 | 0.0902 ± 0.0038 | 0.4127 ± 0.0068 | 0.2373 ± 0.0059 | 0.0567 ± 0.0039 | 1.5803 ± 0.0335 |
| A1 quality only | 0.9553 ± 0.0273 | 0.0736 ± 0.0030 | 0.4102 ± 0.0090 | 0.2136 ± 0.0051 | 0.0241 ± 0.0042 | 1.5305 ± 0.0541 |
| A2 shuffled quality | 0.9521 ± 0.0244 | 0.0809 ± 0.0069 | 0.4078 ± 0.0079 | 0.2223 ± 0.0047 | 0.0433 ± 0.0038 | 1.5450 ± 0.0639 |
| A3 no residual | 0.9515 ± 0.0244 | 0.0808 ± 0.0079 | 0.4075 ± 0.0079 | 0.2221 ± 0.0048 | 0.0432 ± 0.0042 | 1.5424 ± 0.0667 |
| **QR-ATS** | **0.9386 ± 0.0266** | **0.0659 ± 0.0067** | **0.4046 ± 0.0084** | 0.2043 ± 0.0031 | 0.0189 ± 0.0017 | **1.5088 ± 0.0774** |

*Accuracy is 70.39% on held-out corruptions for every method, as it must be: calibration never changes the predicted class. \*ECE is computed within each corruption condition and then averaged.*

Compared with its logits-only twin **B4**, QR-ATS lowers held-out NLL by **0.0127** (95% CI 0.0116 to 0.0138). That is about **1.3%**: small, but the confidence interval is well above zero, and the gain is positive for every one of the three classifiers (0.0097, 0.0135 and 0.0150).

**ECE needs a careful reading.** Averaged per condition, ECE drops by about 18% (0.081 to 0.066). But when **all** held-out images are pooled together, B4 is better calibrated (ECE **0.019** vs **0.044**). Pooled, both methods are over-confident in most confidence bins, and QR-ATS more so. The only two methods whose pooled ECE gets worse are the two that use real quality features (QR-ATS 0.044, A1 0.052); all logits-only methods and the shuffled control stay near 0.019. So the ECE benefit holds when you face one kind of degradation at a time, not for the whole mixture. We do not yet know why the two ways of measuring disagree.

![Reliability diagrams](figures/reliability.png)

*Reliability diagrams on all held-out images, pooled over folds and seeds. A perfectly calibrated model follows the diagonal. The isolated QR-ATS bar near confidence 0.1 holds only 2 of about 2.2 million images.*

### 2. The gain really comes from image quality (H3 ✔)

When the quality vectors were shuffled between images (A2), the advantage vanished completely: A2 performs the same as B4 and as the base-only model A3. The bootstrap confirms QR-ATS beats A2 by **0.0134** NLL (95% CI 0.0123 to 0.0145), and the gain over A2 is positive for all three classifiers.

So the improvement does not come from the extra parameters or the extra training stage. It comes from **genuine information about the image**.

### 3. Clean images did not pay the price

A quality-aware calibrator could, in principle, hurt clean images. We set a guardrail in advance: clean NLL may not rise by more than 0.02 compared with B4. Instead, clean NLL **improved** (0.2219 to 0.2043; 95% CI of the gain 0.0160 to 0.0191), and clean ECE more than halved (0.043 to 0.019). Only B1, which is fitted on clean images alone, is better on clean data, and it is much worse on corrupted data.

### 4. But the help is uneven (H2 ✔)

| Held-out family | B4 | QR-ATS | Gain | 95% CI |
|---|---|---|---|---|
| Noise | 1.5410 | 1.5088 | **+0.032** | 0.031 to 0.034 |
| Weather | 0.5649 | 0.5504 | **+0.015** | 0.013 to 0.016 |
| Blur | 0.9690 | 0.9669 | +0.002 | 0.000 to 0.004 |
| Digital | 0.7304 | 0.7283 | +0.002 | 0.000 to 0.004 |

The gain is positive in all four families, but most of it comes from **noise and weather**. For blur and digital it is close to zero, and on blur QR-ATS cannot be told apart from the shuffled control A2 or the base A3 (their CIs include zero).

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| B4 | 0.480 | 0.666 | 0.895 | 1.154 | 1.562 |
| QR-ATS | **0.465** | **0.656** | **0.889** | **1.139** | **1.545** |
| Gain | +0.015 | +0.010 | +0.006 | +0.015 | +0.017 |

Averaged over families, QR-ATS is better at every severity.

![Family-level NLL](figures/family_bars.png)

*Held-out NLL per corruption family (mean ± SD over three classifiers).*

Looking at every corruption type and severity reveals the full picture:

![NLL gain of QR-ATS over B4 by corruption and severity](figures/heatmap_delta_nll_vs_b4.png)

*Blue cells: QR-ATS is better than B4. Red cells: QR-ATS is worse.*

- At **mild severities (1–3)**, QR-ATS beats B4 on 11–12 of the 15 corruption types (median gain 0.016). Brightness, contrast, defocus blur, elastic transform and fog improve at every severity.
- At **high severities**, the story splits. On **impulse noise** at severity 5, QR-ATS gains a large **+0.311**. On **pixelate** at severity 5, it loses **−0.245**, and it also loses slightly on strong glass, motion and zoom blur.

**Why impulse noise works:** the noise feature detects salt-and-pepper noise directly (it doubles from 0.0086 on clean images to 0.0168 at severity 5). QR-ATS raises the temperature from 2.44 (B4) to 3.57, and ECE falls from 0.318 to 0.184.

**Why pixelate fails:** QR-ATS *lowers* the temperature where it should raise it (2.01 vs 2.56 for B4), so ECE rises from 0.184 to 0.268, while accuracy is only 43%. The quality features explain this: on the calibration images, pixelation keeps sharpness at the clean level (−3.46 vs −3.55; defocus blur drops it to −5.70) and pushes the noise feature *below* that of clean images (0.0012 vs 0.0086). To the features, a heavily pixelated image looks sharp and noise-free. QR-ATS also lowers the temperature on strong blur (2.14–2.35 vs 2.45–2.53). This is supporting evidence, not a causal test.

![NLL by severity](figures/severity_curves.png)

*Macro held-out NLL as corruption severity increases.*

![Mean temperature by severity](figures/temperature_by_severity.png)

*Average learned temperature for each method as severity increases.*

### 5. It is cheap

| Batch size | Quality features (CPU) | Calibrator | Classifier | Full pipeline |
|---|---|---|---|---|
| 1 | 0.56 ms | 0.89 ms | 3.68 ms | 4.02 ms |
| 512 | 109 ms | 0.95 ms | 101 ms | 115 ms |

*Measured on Google Colab with a Tesla T4 GPU.* QR-ATS adds about 9% (batch 1) to 13% (batch 512) to inference time.

---

## What it all means

- **Image quality carries real information about how much to trust a prediction**, even for types of corruption the calibrator never saw. The shuffled-feature control shows this information is genuine.
- **The benefit is modest on average** (about 1.3% NLL; 18% lower ECE per condition, but worse ECE when all images are pooled) and **uneven**: large for noise, useful for weather, negligible for blur and digital, and harmful for heavy pixelation.
- **Hand-crafted quality features can mislead.** When a corruption fools a feature (pixelate looks "sharp"), the calibrator becomes over-confident in exactly the wrong place. This is as important a finding as the average gain.
- These are associations measured under a fixed, locked protocol, not causal claims.

## Limitations

- One dataset (CIFAR-10 / CIFAR-10-C), one architecture (ResNet-18) and three classifier seeds. The bootstrap intervals are conditional on these three trained models.
- B5 is a margin-only proxy, not the official SMART implementation, and B3 is a PTS-style adaptation, not an exact reproduction.
- The calibration-time corruptions were generated with adapted code. Motion blur and snow use a NumPy re-implementation of ImageMagick's motion blur, so they are close to, but not identical with, CIFAR-10-C. The final test used the official arrays.
- The six quality features are simple, hand-crafted descriptors. Richer or learned quality measures might behave differently.
- The ECE improvement depends on how ECE is measured: it holds per condition but reverses when all held-out images are pooled.

## Next steps

- Test the pixelate explanation causally, for example by removing the sharpness or noise feature (a clearly labelled post-hoc analysis).
- Find out why pooled and per-condition ECE disagree.
- Repeat the study on CIFAR-100-C and ImageNet-C, and with other backbones.
- Explore quality features that are harder to fool.

---

## Research paper

The full paper (LaTeX, course template structure, 8 pages of main text) is in [`paper/`](paper). Upload the folder to Overleaf and compile `main.tex`. Set `\anonymoustrue` in `main.tex` for the anonymous venue version.

---

## Data and artifacts

| Resource | Link |
|---|---|
| Google Drive backup (logits, quality features, fitted calibrators, results, figures) | [QR-ATS Drive folder](https://drive.google.com/drive/folders/1gbWGkvZmS4RA1ZuTKi_vLO7GQclLAlF_?usp=sharing) |
| Trained classifier checkpoints | [Kaggle: qr-ats-trained-checkpoints](https://www.kaggle.com/datasets/malii21/qr-ats-trained-checkpoints) |
| Clean logit cache (Student 1) | [Kaggle: qr-ats-s1-clean-logits](https://www.kaggle.com/datasets/malii21/qr-ats-s1-clean-logits) |
| CIFAR-10-C | [Zenodo record 2535967](https://zenodo.org/records/2535967) (CC BY 4.0) |

Large files (`artifacts/`, `*.npz`, checkpoints) are kept out of Git.

**Git tags:** `protocol-lock` marks the frozen code and calibrators before test access (commit `8b1aeac`). `final-results` marks the commit with the final results (commit `c7da388`).

---

## How the repository is organised

```
src/
  data.py, model.py, train.py, checkpoint.py, contracts.py      Student 1: data and backbone
  corruptions.py, quality.py, build_cache.py, cache_io.py       Student 2: corruptions and quality
  calibration.py, baselines.py, train_calibrators.py            Student 3: calibration methods
  metrics.py, evaluate.py, analysis.py, protocol.py, test_access.py   Student 4: evaluation
scripts/     download, extraction, locking, tables, figures and latency scripts
configs/     backbone.yaml, corruptions.yaml, calibration.yaml, folds.yaml
manifests/   fixed split IDs, class map, normalisation statistics
tests/       unit tests for every component
notebooks/   QR_ATS_pipeline.ipynb (GPU), QR_ATS_pipeline_CPU.ipynb, QR_ATS_pipeline_run.ipynb (executed run)
results/     all tables, confidence intervals, decisions, audit, tuning log, protocol lock
figures/     all figures shown above
docs/        protocol, interfaces and documentation for each student
paper/       research paper: main.tex, sections/, references.bib, figures/
S1_RESULTS/  backbone training logs and curves
```

More detail: [Student 1 handoff](docs/s1_handoff.md) · [Corruptions and quality](docs/corruptions_quality.md) · [Calibration](docs/calibration.md) · [Evaluation](docs/evaluation.md) · [Interfaces](docs/interfaces.md) · [Protocol](docs/protocol.md)

---

## Reproducing the study

The easiest way is to open **`notebooks/QR_ATS_pipeline.ipynb`** in Google Colab with a GPU runtime and run the cells from top to bottom. The whole run took about 45 minutes on a Tesla T4.

From a terminal at the repository root:

```bash
pip install imagecorruptions tabulate
python -m pytest -q tests/test_corruptions.py tests/test_quality.py tests/test_calibration.py tests/test_metrics.py tests/test_protocol.py

# 1. Data and classifier checkpoints
python -m scripts.download_cifar10
CKPT=/path/to/qr-ats-trained-checkpoints

# 2. Corrupted calibration images and quality features
python -m src.build_cache --stage calib-images --workers 2
python -m src.build_cache --stage calib-quality
python -m scripts.make_quality_report

# 3. Calibration logits and calibrator training
python -m scripts.extract_condition_logits --set calib --checkpoint-root $CKPT
python -m src.train_calibrators

# 4. Lock the protocol before touching test data
python -m scripts.lock_protocol --note "approved by all members"

# 5. Official test data (only works after the lock)
python -m scripts.download_cifar10c
python -m src.build_cache --stage test-quality
python -m scripts.extract_condition_logits --set test --checkpoint-root $CKPT

# 6. Final evaluation (run once), tables, figures and latency
python -m src.evaluate
python -m scripts.make_tables
python -m scripts.make_figures
python -m scripts.measure_latency --checkpoint-root $CKPT
```

| Step (Tesla T4) | Time |
|---|---|
| Generate 80,000 corrupted calibration images | ~2 min |
| Calibration logits, 3 classifiers | ~1 min |
| Train 120 calibrators | ~29 min |
| Test logits, 3 × 760,000 images | ~8.5 min |
| Final evaluation | < 1 min |

---

## Acknowledgements

Corruption functions adapted from Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* (ICLR 2019), Apache-2.0. Frost textures from the `imagecorruptions` package (Apache-2.0). CIFAR-10 by Krizhevsky, Nair and Hinton.
