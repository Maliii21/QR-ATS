# Student 2 — Corruptions, Quality Features and Caches

Branch: `feature/corruptions-quality`

## Files
| File | Purpose |
|---|---|
| `src/corruptions.py` | 15 CIFAR corruption functions, per-image seeds, fit/dev assignment, official CIFAR-10-C loader |
| `src/quality.py` | The six quality features q |
| `src/build_cache.py` | Builds image, quality and (after lock) test-quality caches |
| `src/cache_io.py` | Keyed `.npz` cache format, validation and join-by-key |
| `scripts/extract_condition_logits.py` | Logits for corrupted fit/dev rows and (after lock) test rows, using S1's frozen models |
| `scripts/download_cifar10c.py` | Downloads and verifies CIFAR-10-C (MD5 + per-file SHA256) |
| `scripts/make_quality_report.py` | Degradation examples, feature plots, data-quality report |
| `configs/corruptions.yaml` | Registry, seeds and data paths |
| `tests/test_corruptions.py`, `tests/test_quality.py` | Unit tests |

## Fit/dev corruption protocol
- Rows: every `calibrator_fit` (4,000) and `calibrator_dev` (1,000) image appears once clean and once per corruption type: 5,000 × 16 = **80,000 rows**.
- Severity: inside each (split, class, type), source IDs are permuted with seed `[2026, split_code, type_index, class]` and severities cycle 1→5 along the permutation. Fit: 80 images per class/type/severity; dev: 20.
- Each image's randomness comes from `sha256("2026|split|source_id|type|severity")`, so any single row can be regenerated exactly.
- Only training-source IDs are corrupted. Test data is never generated: the final evaluation uses the published CIFAR-10-C arrays.

## Corruption code (attribution and deviations)
Adapted from Hendrycks & Dietterich (ICLR 2019), `make_cifar_c.py` in `hendrycks/robustness` (Apache-2.0), with CIFAR severity parameters. Frost overlays come from the `imagecorruptions` package (Apache-2.0). Version string: `qr-ats-cifar-c-adapted-v1`.

Disclosed differences from the reference code:
1. Explicit `np.random.Generator` per image instead of the global RNG.
2. `motion_blur` and the streaks in `snow` used ImageMagick (Wand). We use the NumPy re-implementation from `imagecorruptions`, so those images are close to, but not bit-identical with, the benchmark.
3. `skimage` Gaussian blur → identical `scipy.ndimage.gaussian_filter` call; HSV via matplotlib.
4. `glass_blur` keeps the reference behaviour exactly (its "swap" copies one pixel, because of NumPy views).

These differences affect only fit/dev images. Report them in the paper.

## Quality features (order is fixed)
Computed from raw RGB in [0, 1], gray `g = 0.299R + 0.587G + 0.114B`. 3×3 filters use symmetric padding (= scipy `mode="reflect"`).

| # | Feature | Definition |
|---|---|---|
| 0 | brightness | mean(g) |
| 1 | contrast | population std(g) |
| 2 | sharpness | log(var(4-neighbour Laplacian of g) + 1e-6) |
| 3 | noise | median(abs(g − median3×3(g))) |
| 4 | clipping | fraction of g ≤ 0.02 or ≥ 0.98 |
| 5 | blockiness | mean abs neighbour difference across 8-px boundaries − elsewhere, both axes |

No labels, corruption type, severity or clean reference enter q. q describes degradation; it is **not** a correctness signal. Standardisation is done by S3 per fold using fit rows only.

## Cache contract
Every cache is an `.npz` with `source_ids, splits, labels, corruption_types, families, severities` plus `images` (uint8), `quality` (float32 ×6) or `logits` (float32 ×10). A JSON sidecar stores the SHA256. Joins use the key `(source_id, corruption_type, severity)`; duplicates, missing keys, non-finite values and label/split/family mismatches are rejected.

| Cache | Rows |
|---|---|
| `artifacts/corruptions/calib_images.npz` | 80,000 |
| `artifacts/quality/calib_quality.npz` | 80,000 |
| `artifacts/logits/calib_seed_<seed>.npz` | 80,000 per seed |
| `artifacts/quality/test_quality.npz` (after lock) | 760,000 |
| `artifacts/logits/test_seed_<seed>.npz` (after lock) | 760,000 per seed |

## CIFAR-10-C checks
Archive MD5 `56bf5dcef84df0e2308c6dcbcbbd8499` (Zenodo record 2535967, CC BY 4.0). Every (type, severity) block's labels are compared with the 10,000 official test labels, and the test labels with the split manifest.
