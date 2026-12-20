# Student 4 — Evaluation, Statistics and Reproducibility

Branch: `feature/evaluation`

## Files
| File | Purpose |
|---|---|
| `src/metrics.py` | NLL, 15-bin ECE, Brier, accuracy, reliability bins, paired bootstrap |
| `src/protocol.py`, `scripts/lock_protocol.py` | Gate G3 protocol lock; test access refused without it |
| `src/test_access.py` | Locked loader for clean test + CIFAR-10-C |
| `src/evaluate.py` | Single final evaluation run with invariance audit |
| `src/analysis.py` | Aggregation, bootstrap contributions, guardrail, decisions, case analysis |
| `scripts/make_tables.py`, `scripts/make_figures.py` | All tables and figures from code |
| `scripts/measure_latency.py` | Batch 1/512 latency |
| `tests/test_metrics.py` | Hand-calculated metric tests; bootstrap statistic = table statistic |

## Locked metric rules
- **NLL** (primary): −mean log p(y) from a stable log-softmax.
- **ECE**: 15 equal-width bins; bin k = (k/15, (k+1)/15], 0 goes to bin 0; empty bins contribute 0; confidence = max p.
- **Brier**: mean of the summed squared error over the 10 classes.
- **Accuracy**: argmax must equal the raw classifier argmax for every method (checked; the run stops otherwise).

## Aggregation
Per seed: mean over severities → over types in the held-out family → over the 4 families equally (macro). Clean: mean of the 4 folds' clean results. Report mean ± sample SD over 3 seeds. Folds are never treated as seeds.

## Paired bootstrap
ΔNLL = NLL(baseline) − NLL(QR-ATS). Each image i gets the contribution c_i such that mean(c) equals the macro ΔNLL. 2,000 replicates resample the 10,000 test IDs; the same IDs are used for every condition and seed, so pairing is preserved. 95% percentile interval. The CI is conditional on the trained models; `seed_effects.csv` shows the seed-to-seed variation.

## Decision rules
- H1 (vs B4) and H3 (vs A2): supported if the macro ΔNLL CI is entirely above 0; otherwise reported as mixed or contradicted.
- H2: per-family CIs vs B4; "consistent" only if every family's CI is above 0.
- Clean guardrail: mean clean NLL increase vs B4 ≤ 0.02 nats.
- Read ECE/Brier alongside NLL. No causal claims. Null and negative results are reported.
- Case analysis is rule-based: the 2 largest gains and 2 largest losses vs B4 by condition.

## Order of operations
fit artifacts → `lock_protocol` + git tag → test logits + test quality → `evaluate` (once) → tables/figures.
