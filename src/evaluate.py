"""Final evaluation on official test data (Student 4). Run ONCE after the lock.

  python -m src.evaluate

Reads (all frozen before the lock)
  fitted_models/seed_<s>/fold_<f>/*.pt, scalers.json
  artifacts/logits/test_seed_<s>.npz, artifacts/quality/test_quality.npz
Writes
  results/per_condition_metrics.csv   one row per seed x fold x method x condition
  results/reliability_bins.csv        pooled held-out reliability data
  results/audit.json                  probability sums, argmax invariance, ID/fold checks
  artifacts/eval/losses_seed<s>_fold<f>.npz  per-image NLL for the bootstrap
No fitting or model selection happens here.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.baselines import METHODS, build_model
from src.cache_io import align_to, load_cache
from src.calibration import Standardizer, logit_summary
from src.contracts import CORRUPTION_TO_FAMILY
from src.metrics import N_BINS, all_metrics, log_softmax, nll_per_example, reliability_bins
from src.protocol import require_lock
from src.train_calibrators import FOLD_INDEX, permutation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
SEEDS = (42, 123, 2026)
FIELDS = ["model_seed", "fold", "method", "corruption_type", "family", "severity", "condition_kind",
          "n", "nll", "ece", "brier", "accuracy", "mean_temperature", "argmax_unchanged"]


def load_fold_models(fold_dir: Path, methods, device="cpu"):
    scalers = json.loads((fold_dir / "scalers.json").read_text())
    models = {}
    for method in methods:
        ckpt = torch.load(fold_dir / f"{method}.pt", map_location="cpu", weights_only=False)
        model = build_model(ckpt["spec"])
        model.load_state_dict(ckpt["state_dict"])
        models[method] = model.to(device).eval()
    return scalers, models


def evaluate(args):
    lock = require_lock(args.lock) if args.lock else require_lock()
    out_csv = args.results / "per_condition_metrics.csv"
    if out_csv.exists() and not args.force:
        raise SystemExit(f"{out_csv} exists. Final evaluation runs once; use --force only to "
                         "reproduce the same locked run (it is logged in audit.json).")
    shuf_seed = __import__("yaml").safe_load(open(PROJECT_ROOT / "configs" / "calibration.yaml"))["shuffle"]["seed"]

    quality = load_cache(args.quality, "quality")
    rows, rel_rows = [], []
    audit = {"lock_created_utc": lock["created_utc"], "lock_git_commit": lock["git_commit"],
             "forced_rerun": bool(args.force), "checks": []}
    (ARTIFACTS / "eval").mkdir(parents=True, exist_ok=True)
    start = time.time()

    for seed in args.seeds:
        lg = load_cache(args.logits_dir / f"test_seed_{seed}.npz", "logits")
        if set(np.unique(lg["splits"])) != {"test"}:
            raise RuntimeError("Test logit cache contains non-test rows.")
        pos = align_to(lg, quality)
        q_all = quality["quality"][pos]
        types = np.asarray(lg["corruption_types"]).astype(str)
        fams = np.asarray(lg["families"]).astype(str)
        sev = np.asarray(lg["severities"])
        sids = np.asarray(lg["source_ids"]).astype(str)

        for fold in args.folds:
            fold_dir = args.fitted / f"seed_{seed}" / f"fold_{fold}"
            scalers, models = load_fold_models(fold_dir, args.methods)
            if fold in scalers["seen_families"] or scalers["held_out_family"] != fold:
                raise RuntimeError(f"Fold metadata inconsistent for {fold_dir}")
            l_scaler = Standardizer.from_dict(scalers["logit_summary"])
            q_scaler = Standardizer.from_dict(scalers["quality"])

            mask = (fams == fold) | (types == "clean")
            idx = np.flatnonzero(mask)
            # Order rows by (condition, source id) so loss arrays are aligned by image.
            order = np.lexsort((sids[idx], sev[idx], types[idx]))
            idx = idx[order]
            z = lg["logits"][idx].astype(np.float32)
            y = np.asarray(lg["labels"])[idx]
            t_rows, s_rows = types[idx], sev[idx]
            zt = torch.as_tensor(z)
            l_std = torch.as_tensor(l_scaler.transform(logit_summary(zt).numpy()))
            q_std = q_scaler.transform(q_all[idx])
            # A2: whole-vector permutation within held-out rows and within clean rows.
            q_shuf = q_std.copy()
            for part, sel in (("test", t_rows != "clean"), ("test_clean", t_rows == "clean")):
                where = np.flatnonzero(sel)
                q_shuf[where] = q_std[where][permutation(len(where), fold, part, shuf_seed)]
            q_std, q_shuf = torch.as_tensor(q_std), torch.as_tensor(q_shuf)

            raw_pred = z.argmax(1)
            conditions = sorted(set(zip(t_rows.tolist(), s_rows.tolist())), key=lambda c: (c[0] != "clean", c))
            losses = {}
            for method, model in models.items():
                with torch.no_grad():
                    temp, _ = model(l_std, q_shuf if method == "A2" else q_std)
                temp = temp.numpy().astype(np.float64)
                logp = log_softmax(z.astype(np.float64) / temp[:, None])
                probs_sum_err = float(np.abs(np.exp(logp).sum(1) - 1).max())
                unchanged = bool(np.array_equal(logp.argmax(1), raw_pred))
                audit["checks"].append({"seed": seed, "fold": fold, "method": method, "rows": int(len(y)),
                                        "max_prob_sum_error": probs_sum_err, "argmax_unchanged": unchanged,
                                        "min_T": float(temp.min()), "max_T": float(temp.max())})
                if not unchanged or probs_sum_err > 1e-6:
                    raise RuntimeError(f"Invariant failed for {method} seed {seed} fold {fold}")
                per_img = nll_per_example(logp, y)
                cond_losses = []
                for ctype, s in conditions:
                    m = (t_rows == ctype) & (s_rows == s)
                    met = all_metrics(logp[m], y[m])
                    rows.append({"model_seed": seed, "fold": fold, "method": method, "corruption_type": ctype,
                                 "family": CORRUPTION_TO_FAMILY[ctype], "severity": int(s),
                                 "condition_kind": "clean" if ctype == "clean" else "held_out",
                                 "n": int(m.sum()), **{k: round(v, 8) for k, v in met.items()},
                                 "mean_temperature": round(float(temp[m].mean()), 6),
                                 "argmax_unchanged": unchanged})
                    cond_losses.append(per_img[m].astype(np.float32))
                losses[method] = np.stack(cond_losses)
                held = t_rows != "clean"
                counts, conf, acc = reliability_bins(np.exp(logp[held]), y[held])
                for b in range(N_BINS):
                    rel_rows.append({"model_seed": seed, "fold": fold, "method": method, "bin": b,
                                     "count": int(counts[b]), "mean_confidence": conf[b], "accuracy": acc[b]})
            ids = sids[idx][(t_rows == conditions[0][0]) & (s_rows == conditions[0][1])]
            np.savez_compressed(ARTIFACTS / "eval" / f"losses_seed{seed}_fold{fold}.npz",
                                conditions=np.array([f"{c}|{s}" for c, s in conditions]),
                                source_ids=ids, **losses)
            print(f"seed {seed} fold {fold}: {len(y)} rows, {len(models)} methods "
                  f"({time.time() - start:.0f}s)", flush=True)

    # ID disjointness audit: test IDs never appear in calibrator fit/dev caches.
    calib = load_cache(args.calib_quality, "quality")
    audit["test_ids_in_calibration_caches"] = int(np.char.startswith(
        np.asarray(calib["source_ids"]).astype(str), "test:").sum())
    audit["n_rows"] = len(rows)
    args.results.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(args.results / "reliability_bins.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rel_rows[0]))
        writer.writeheader()
        writer.writerows(rel_rows)
    (args.results / "audit.json").write_text(json.dumps(audit, indent=2))
    print(f"Wrote {out_csv} ({len(rows)} rows). All invariants passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fitted", type=Path, default=PROJECT_ROOT / "fitted_models")
    parser.add_argument("--logits-dir", type=Path, default=ARTIFACTS / "logits")
    parser.add_argument("--quality", type=Path, default=ARTIFACTS / "quality" / "test_quality.npz")
    parser.add_argument("--calib-quality", type=Path, default=ARTIFACTS / "quality" / "calib_quality.npz")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--folds", nargs="+", default=list(FOLD_INDEX))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--force", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
