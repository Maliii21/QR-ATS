# Student 3 — QR-ATS, Baselines and Ablations

Branch: `feature/calibration`

## Files
| File | Purpose |
|---|---|
| `src/calibration.py` | Features l, standardiser, temperature modules, losses, condition weights |
| `src/baselines.py` | Method registry B0–B5, A1–A3, QR-ATS |
| `src/train_calibrators.py` | Per seed × fold fitting with fit/dev rows only |
| `configs/calibration.yaml`, `configs/folds.yaml` | All budgets, grids, seeds and folds |
| `tests/test_calibration.py` | Parameter counts, T=1 init, argmax invariance, folds, smoke training |

## Method
```
l = [10 sorted mean-centred logits, top-2 gap, max p, entropy]   (13)
q = 6 quality features                                           (6)
l, q standardised with fold fit rows (pop. std, floor 1e-6, clip ±5)

a(l):   13 -> 32 -> 1  (ReLU)             stage 1, then frozen
b(l,q): 19 -> 16 -> 1  (ReLU)             stage 2
delta = 2 tanh(b(l,q))
T(x)  = 0.1 + 9.9 sigmoid(a(l) + delta)
p_cal = softmax(z / T(x))
```
Init: base final weights 0, bias log(0.9/9) (T = 1); residual final layer 0 (delta = 0). T > 0 keeps every argmax.

## Algorithm (per model seed s and held-out family F)
1. Join logits and q by key. Fit rows = `calibrator_fit` minus family F; dev rows = `calibrator_dev` minus family F. Assert no F rows, no fit/dev overlap, no test IDs.
2. Fit the l and q standardisers on fit rows.
3. Row weights: clean 20%; each seen family 80%/3; equal across types, and across severities within a type.
4. Stage 1: train a(l) with weighted NLL, Adam 1e-3, batch 512, ≤40 epochs, patience 5 on weighted dev NLL → **A3**.
5. Stage 2: freeze a; train the residual with weighted NLL + λ·weighted mean(δ²); grid lr {3e-4, 1e-3} × λ {0, 1e-3}; ≤50 epochs, patience 5. Same for **QR-ATS** (input [l,q]), **B4** (input l, 13→22→1) and **A2** (QR-ATS with shuffled q).
6. Pick the trial with the lowest weighted dev NLL; ties keep the earlier grid trial.
7. Save checkpoints, scalers, A2 permutation manifest and every trial in `results/tuning_log.csv`.

## Methods
| Method | Description | Params |
|---|---|---|
| B0 | T = 1 | 0 |
| B1 | scalar T, LBFGS, clean fit rows only | 1 |
| B2 | scalar T, LBFGS, weighted clean + seen families | 1 |
| B3 | PTS-style adaptive T from l (13→54→1), 4-trial lr × wd grid, ≤90 epochs | 811 |
| B4 | matched residual on l only | 812 |
| B5 | **proxy**: adaptive T from the top-2 margin only (1→16→1). Not the SMART authors' code | 49 |
| A1 | adaptive T from q only (6→102→1) | 817 |
| A2 | QR-ATS with q vectors permuted within each partition (seed 7351) | 818 |
| A3 | stage-1 base only | 481 |
| QR-ATS | base + joint residual | 818 |

Honesty notes for the paper: B3 is an adaptation, not an exact PTS reproduction. B5 is a margin-only proxy; if the SMART code is later run, report it separately and keep the proxy label here.

## Fairness and leakage rules
- Same rows, weights, seeds and four-trial budgets for all adaptive methods.
- Training seed per run: `model_seed*1e5 + fold*1e4 + method*100 + trial`.
- A2 permutations depend only on (seed 7351, fold, partition), never on labels.
- The training script refuses any cache that contains `test` rows.
