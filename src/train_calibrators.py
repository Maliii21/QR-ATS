"""Fit every method for every model seed and fold, using fit/dev rows only.

  python -m src.train_calibrators                       # all seeds, folds, methods
  python -m src.train_calibrators --seeds 42 --folds noise   # a subset

Inputs (outside Git)
  artifacts/logits/calib_seed_<seed>.npz   (S1/S2: logits for 80k fit/dev rows)
  artifacts/quality/calib_quality.npz      (S2: quality features)
Outputs
  fitted_models/seed_<s>/fold_<family>/{METHOD}.pt, scalers.json,
      selection.json, a2_permutation.npz
  results/tuning_log.csv, results/parameter_counts.csv
No official test data is read here.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from src.baselines import METHODS, build_model, method_spec
from src.cache_io import align_to, load_cache, subset
from src.calibration import (
    ResidualTemperature,
    ScalarTemperature,
    Standardizer,
    condition_weights,
    count_parameters,
    logit_summary,
    per_example_nll,
)
from src.contracts import CORRUPTION_TO_FAMILY

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
FOLD_INDEX = {"noise": 0, "blur": 1, "weather": 2, "digital": 3}
PARTITION_CODE = {"calibrator_fit": 1, "calibrator_dev": 2, "test": 3, "test_clean": 4}

TUNING_FIELDS = ["model_seed", "fold", "method", "stage", "trial", "lr", "weight_decay", "lam",
                 "epochs_run", "best_epoch", "dev_weighted_nll", "selected", "seconds", "trainable_params"]


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_seed(model_seed: int, fold: str, method: str, trial: int) -> int:
    """Registered training seed for (model_seed, fold, method, trial)."""

    return int(model_seed * 100000 + FOLD_INDEX[fold] * 10000 + METHODS.index(method) * 100 + trial)


def permutation(n: int, fold: str, partition: str, seed: int) -> np.ndarray:
    """Whole-vector q permutation for A2, independent of labels and model seed."""

    return np.random.default_rng([seed, FOLD_INDEX[fold], PARTITION_CODE[partition]]).permutation(n)


@dataclass
class Part:
    z: torch.Tensor
    l: torch.Tensor
    q: torch.Tensor
    q_shuf: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor        # weights summing to 1
    clean: torch.Tensor    # bool

    def __len__(self):
        return len(self.y)


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def load_joined(model_seed: int, logits_dir: Path, quality_path: Path) -> dict:
    lg = load_cache(logits_dir / f"calib_seed_{model_seed}.npz", "logits")
    qc = load_cache(quality_path, "quality")
    for cache, name in ((lg, "logits"), (qc, "quality")):
        if np.any(np.asarray(cache["splits"]).astype(str) == "test"):
            raise RuntimeError(f"{name} cache contains official test rows; refusing.")
    pos = align_to(lg, qc)
    if len(pos) != len(qc["keys"]):
        raise RuntimeError("Quality cache has rows without logits.")
    lg["quality"] = qc["quality"][pos]
    return lg


def fold_masks(data: dict, held_out: str, folds_cfg: dict):
    fams = np.asarray(data["families"]).astype(str)
    split = np.asarray(data["splits"]).astype(str)
    types = np.asarray(data["corruption_types"]).astype(str)
    held_types = set(folds_cfg["folds"][held_out])
    if {t for t, f in CORRUPTION_TO_FAMILY.items() if f == held_out} != held_types:
        raise RuntimeError("folds.yaml does not match the corruption registry.")
    keep = fams != held_out
    fit = keep & (split == "calibrator_fit")
    dev = keep & (split == "calibrator_dev")
    # Leakage checks.
    assert not np.isin(types[fit | dev], list(held_types)).any(), "held-out family leaked"
    sid = np.asarray(data["source_ids"]).astype(str)
    assert not set(sid[fit]) & set(sid[dev]), "fit/dev source overlap"
    assert not np.char.startswith(sid[fit | dev], "test:").any(), "test IDs in fit/dev"
    seen = sorted(set(fams[fit]) - {"clean"})
    assert len(seen) == 3 and held_out not in seen and "clean" in set(fams[fit])
    return fit, dev


def make_part(d: dict, l_scaler, q_scaler, perm, clean_weight, device) -> Part:
    z = torch.as_tensor(d["logits"], dtype=torch.float32)
    l_std = l_scaler.transform(logit_summary(z).numpy())
    q_std = q_scaler.transform(d["quality"])
    w = condition_weights(d["corruption_types"], d["families"], d["severities"], clean_weight)
    return Part(
        z=z.to(device),
        l=torch.as_tensor(l_std, device=device),
        q=torch.as_tensor(q_std, device=device),
        q_shuf=torch.as_tensor(q_std[perm], device=device),
        y=torch.as_tensor(d["labels"], dtype=torch.long, device=device),
        w=torch.as_tensor(w, dtype=torch.float32, device=device),
        clean=torch.as_tensor(np.asarray(d["corruption_types"]).astype(str) == "clean", device=device),
    )


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------

def q_for(part: Part, method: str):
    return part.q_shuf if method == "A2" else part.q


@torch.no_grad()
def weighted_nll(model, part: Part, method: str, weights=None) -> float:
    model.eval()
    t, _ = model(part.l, q_for(part, method))
    w = part.w if weights is None else weights
    return float((w * per_example_nll(part.z, t, part.y)).sum())


def train_adam(model, params, fit: Part, dev: Part, method: str, *, lr, weight_decay=0.0, lam=0.0,
               batch_size=512, max_epochs=40, patience=5, seed=0):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    n = len(fit)
    w_scaled = fit.w * n  # mean 1, so minibatch mean is unbiased for the weighted loss
    best = (weighted_nll(model, dev, method), 0, {k: v.clone() for k, v in model.state_dict().items()})
    bad, epoch = 0, 0
    q_fit = q_for(fit, method)
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(n, generator=gen).to(fit.z.device).split(batch_size):
            t, delta = model(fit.l[idx], q_fit[idx])
            nll = per_example_nll(fit.z[idx], t, fit.y[idx])
            loss = (w_scaled[idx] * nll).mean()
            if lam:
                loss = loss + lam * (w_scaled[idx] * delta ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dev_nll = weighted_nll(model, dev, method)
        if dev_nll < best[0]:
            best = (dev_nll, epoch, {k: v.clone() for k, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best[2])
    return {"epochs_run": epoch, "best_epoch": best[1], "dev_weighted_nll": best[0]}


def fit_scalar(fit: Part, weights: torch.Tensor, cfg) -> ScalarTemperature:
    model = ScalarTemperature().to(fit.z.device)
    opt = torch.optim.LBFGS([model.score], lr=cfg["lr"], max_iter=cfg["max_iter"],
                            line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        t, _ = model(fit.l)
        loss = (weights * per_example_nll(fit.z, t, fit.y)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return model


# ------------------------------------------------------------------
# One seed / fold
# ------------------------------------------------------------------

def fit_fold(data, model_seed, fold, cfg, folds_cfg, out_dir: Path, methods, device, log_rows):
    fit_mask, dev_mask = fold_masks(data, fold, folds_cfg)
    fit_d, dev_d = subset(data, fit_mask), subset(data, dev_mask)

    l_scaler = Standardizer().fit(logit_summary(torch.as_tensor(fit_d["logits"])).numpy())
    q_scaler = Standardizer().fit(fit_d["quality"])
    shuf_seed = cfg["shuffle"]["seed"]
    perm_fit = permutation(len(fit_d["labels"]), fold, "calibrator_fit", shuf_seed)
    perm_dev = permutation(len(dev_d["labels"]), fold, "calibrator_dev", shuf_seed)
    cw = cfg["weights"]["clean"]
    fit = make_part(fit_d, l_scaler, q_scaler, perm_fit, cw, device)
    dev = make_part(dev_d, l_scaler, q_scaler, perm_dev, cw, device)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scalers.json").write_text(json.dumps({
        "model_seed": model_seed, "held_out_family": fold,
        "seen_families": sorted(set(np.asarray(fit_d["families"]).astype(str)) - {"clean"}),
        "n_fit_rows": int(len(fit)), "n_dev_rows": int(len(dev)),
        "logit_summary": l_scaler.to_dict(), "quality": q_scaler.to_dict(),
    }, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "a2_permutation.npz",
                        fit_keys=fit_d["keys"], fit_perm=perm_fit,
                        dev_keys=dev_d["keys"], dev_perm=perm_dev, seed=shuf_seed)

    selection = {}

    def save(method, model, extra):
        spec = method_spec(method, cfg)
        torch.save({"spec": spec, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "model_seed": model_seed, "fold": fold, **extra}, out_dir / f"{method}.pt")
        selection[method] = extra

    def log(method, stage, trial, info, model, seconds, selected, lr="", wd="", lam=""):
        log_rows.append({"model_seed": model_seed, "fold": fold, "method": method, "stage": stage,
                         "trial": trial, "lr": lr, "weight_decay": wd, "lam": lam,
                         "epochs_run": info.get("epochs_run", ""), "best_epoch": info.get("best_epoch", ""),
                         "dev_weighted_nll": round(info["dev_weighted_nll"], 6), "selected": selected,
                         "seconds": round(seconds, 2), "trainable_params": count_parameters(model)})

    # B0
    if "B0" in methods:
        m = build_model(method_spec("B0", cfg)).to(device)
        log("B0", "none", 0, {"dev_weighted_nll": weighted_nll(m, dev, "B0")}, m, 0, True)
        save("B0", m, {"dev_weighted_nll": weighted_nll(m, dev, "B0")})

    # B1 clean-only TS, B2 pooled weighted TS
    for method in ("B1", "B2"):
        if method not in methods:
            continue
        start = time.time()
        if method == "B1":
            w = fit.clean.float() / fit.clean.float().sum()
        else:
            w = fit.w
        m = fit_scalar(fit, w, cfg["scalar_ts"])
        with torch.no_grad():
            t = float(m(fit.l[:1])[0][0])
        info = {"dev_weighted_nll": weighted_nll(m, dev, method), "temperature": t}
        log(method, "lbfgs", 0, info, m, time.time() - start, True)
        save(method, m, info)

    # Stage 1: shared base a(l)  (A3; base for QR-ATS, B4, A2)
    needs_base = {"A3", "QRATS", "B4", "A2"} & set(methods)
    if needs_base:
        s1 = cfg["stage1"]
        torch.manual_seed(run_seed(model_seed, fold, "A3", 0))
        base_model = build_model(method_spec("A3", cfg)).to(device)
        start = time.time()
        info = train_adam(base_model, base_model.base.parameters(), fit, dev, "A3", lr=s1["lr"],
                          batch_size=s1["batch_size"], max_epochs=s1["max_epochs"],
                          patience=s1["patience"], seed=run_seed(model_seed, fold, "A3", 0))
        log("A3", "stage1", 0, info, base_model, time.time() - start, True, lr=s1["lr"])
        save("A3", base_model, info)
        base_state = base_model.base.state_dict()

    # Stage 2: residual methods, base frozen, 4 trials each
    s2 = cfg["stage2"]
    for method in ("QRATS", "B4", "A2"):
        if method not in methods:
            continue
        best = None
        trial_rows = []
        for trial, hp in enumerate(s2["grid"]):
            torch.manual_seed(run_seed(model_seed, fold, method, trial))
            m: ResidualTemperature = build_model(method_spec(method, cfg)).to(device)
            m.base.load_state_dict(base_state)
            m.base.requires_grad_(False)
            start = time.time()
            info = train_adam(m, m.residual.parameters(), fit, dev, method, lr=hp["lr"], lam=hp["lam"],
                              batch_size=s2["batch_size"], max_epochs=s2["max_epochs"],
                              patience=s2["patience"], seed=run_seed(model_seed, fold, method, trial))
            trial_rows.append((trial, hp, info, m, time.time() - start))
            if best is None or info["dev_weighted_nll"] < best[2]["dev_weighted_nll"]:
                best = (trial, hp, info, m)
        for trial, hp, info, m, sec in trial_rows:
            log(method, "stage2", trial, info, m, sec, trial == best[0], lr=hp["lr"], lam=hp["lam"])
        m = best[3]
        m.base.requires_grad_(True)
        save(method, m, {**best[2], "trial": best[0], **best[1]})

    # Direct adaptive temperature methods: B3 (l), A1 (q), B5 proxy (margin)
    dcfg = cfg["direct"]
    for method in ("B3", "A1", "B5"):
        if method not in methods:
            continue
        best = None
        trial_rows = []
        for trial, hp in enumerate(dcfg["grid"]):
            torch.manual_seed(run_seed(model_seed, fold, method, trial))
            m = build_model(method_spec(method, cfg)).to(device)
            start = time.time()
            info = train_adam(m, m.parameters(), fit, dev, method, lr=hp["lr"], weight_decay=hp["weight_decay"],
                              batch_size=dcfg["batch_size"], max_epochs=dcfg["max_epochs"],
                              patience=dcfg["patience"], seed=run_seed(model_seed, fold, method, trial))
            trial_rows.append((trial, hp, info, m, time.time() - start))
            if best is None or info["dev_weighted_nll"] < best[2]["dev_weighted_nll"]:
                best = (trial, hp, info, m)
        for trial, hp, info, m, sec in trial_rows:
            log(method, "direct", trial, info, m, sec, trial == best[0], lr=hp["lr"], wd=hp["weight_decay"])
        save(method, best[3], {**best[2], "trial": best[0], **best[1]})

    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, default=float), encoding="utf-8")
    return selection


def parameter_counts(cfg) -> list[dict]:
    rows = []
    for method in METHODS:
        m = build_model(method_spec(method, cfg))
        rows.append({"method": method, "parameters": count_parameters(m)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "calibration.yaml")
    parser.add_argument("--folds-config", type=Path, default=PROJECT_ROOT / "configs" / "folds.yaml")
    parser.add_argument("--logits-dir", type=Path, default=ARTIFACTS / "logits")
    parser.add_argument("--quality", type=Path, default=ARTIFACTS / "quality" / "calib_quality.npz")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "fitted_models")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--folds", nargs="+", default=list(FOLD_INDEX), choices=list(FOLD_INDEX))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    folds_cfg = load_yaml(args.folds_config)
    seeds = args.seeds or cfg["model_seeds"]
    torch.set_num_threads(max(1, torch.get_num_threads()))
    args.results.mkdir(parents=True, exist_ok=True)

    counts = parameter_counts(cfg)
    expected = {"B0": 0, "B1": 1, "B2": 1, "B3": 811, "B4": 812, "A1": 817, "A2": 818, "A3": 481, "QRATS": 818}
    for row in counts:
        if row["method"] in expected and row["parameters"] != expected[row["method"]]:
            raise RuntimeError(f"Parameter count mismatch for {row['method']}: {row['parameters']}")
    with open(args.results / "parameter_counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "parameters"])
        writer.writeheader()
        writer.writerows(counts)

    log_path = args.results / "tuning_log.csv"
    log_rows = []
    if log_path.exists():
        with open(log_path, newline="") as f:
            log_rows = [r for r in csv.DictReader(f)
                        if not (int(r["model_seed"]) in seeds and r["fold"] in args.folds and r["method"] in args.methods)]

    total = time.time()
    for seed in seeds:
        data = load_joined(seed, args.logits_dir, args.quality)
        for fold in args.folds:
            start = time.time()
            sel = fit_fold(data, seed, fold, cfg, folds_cfg, args.out / f"seed_{seed}" / f"fold_{fold}",
                           args.methods, args.device, log_rows)
            summary = ", ".join(f"{k}={v['dev_weighted_nll']:.4f}" for k, v in sel.items())
            print(f"seed {seed} fold {fold} ({time.time() - start:.0f}s): {summary}", flush=True)
            with open(log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=TUNING_FIELDS)
                writer.writeheader()
                writer.writerows(log_rows)
    print(f"All calibrators fitted in {time.time() - total:.0f}s. Log: {log_path}")


if __name__ == "__main__":
    main()
