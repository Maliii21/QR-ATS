"""Aggregation, paired bootstrap and decision rules (Student 4).

Aggregation (per model seed): average over severities -> over types within
the held-out family -> over the four families equally ("macro"). Clean
metrics: average the clean result of the four folds equally. Seeds are then
summarised as mean +- sample SD (ddof=1). Folds are never treated as seeds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import paired_bootstrap

FAMILIES = ("noise", "blur", "weather", "digital")
METRICS = ("nll", "ece", "brier", "accuracy")
MAIN = "QRATS"
GUARDRAIL_NATS = 0.02


def held_out(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["condition_kind"] == "held_out"]


def family_by_seed(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """[seed, method, family] value: mean over severities, then types."""

    h = held_out(df)
    per_type = h.groupby(["model_seed", "method", "family", "corruption_type"])[metric].mean()
    return per_type.groupby(["model_seed", "method", "family"]).mean().reset_index()


def macro_by_seed(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    fam = family_by_seed(df, metric)
    return fam.groupby(["model_seed", "method"])[metric].mean().reset_index()


def worst_family_by_seed(df: pd.DataFrame, metric: str = "nll") -> pd.DataFrame:
    fam = family_by_seed(df, metric)
    return fam.groupby(["model_seed", "method"])[metric].max().reset_index()


def clean_by_seed(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    c = df[df["condition_kind"] == "clean"]
    return c.groupby(["model_seed", "method"])[metric].mean().reset_index()


def severity_by_seed(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    h = held_out(df)
    per_type = h.groupby(["model_seed", "method", "severity", "family", "corruption_type"])[metric].mean()
    per_fam = per_type.groupby(["model_seed", "method", "severity", "family"]).mean()
    return per_fam.groupby(["model_seed", "method", "severity"]).mean().reset_index()


def mean_sd(frame: pd.DataFrame, value: str, by) -> pd.DataFrame:
    g = frame.groupby(by)[value]
    out = g.agg(["mean", lambda s: s.std(ddof=1) if len(s) > 1 else np.nan, "count"]).reset_index()
    out.columns = [*([by] if isinstance(by, str) else by), "mean", "sd", "n_seeds"]
    return out


# ------------------------------------------------------------------
# Paired bootstrap over test IDs
# ------------------------------------------------------------------

def load_losses(loss_dir: Path, seeds, folds=FAMILIES) -> dict:
    out = {}
    for seed in seeds:
        for fold in folds:
            with np.load(Path(loss_dir) / f"losses_seed{seed}_fold{fold}.npz") as d:
                out[(seed, fold)] = {k: d[k] for k in d.files}
    return out


def contribution(losses: dict, baseline: str, method: str = MAIN, families=FAMILIES,
                 kind: str = "held_out") -> np.ndarray:
    """Per-image contribution c_i such that mean_i(c_i) equals the macro
    Delta NLL = NLL(baseline) - NLL(method), using the same weighting as
    ``macro_by_seed`` (or clean averaged over folds when kind='clean')."""

    seeds = sorted({s for s, _ in losses})
    ids = None
    total = None
    for seed in seeds:
        for fam in families:
            d = losses[(seed, fam)]
            if ids is None:
                ids = d["source_ids"]
                total = np.zeros(len(ids))
            elif not np.array_equal(ids, d["source_ids"]):
                raise RuntimeError("Loss arrays are not aligned by source ID.")
            conds = [c.split("|") for c in d["conditions"]]
            delta = d[baseline].astype(np.float64) - d[method].astype(np.float64)
            if kind == "clean":
                rows = [i for i, (t, _) in enumerate(conds) if t == "clean"]
                weights = {i: 1.0 for i in rows}
            else:
                rows = [i for i, (t, _) in enumerate(conds) if t != "clean"]
                types = sorted({conds[i][0] for i in rows})
                weights = {}
                for i in rows:
                    t = conds[i][0]
                    n_sev = sum(1 for j in rows if conds[j][0] == t)
                    weights[i] = 1.0 / len(types) / n_sev
            for i, w in weights.items():
                total += w * delta[i] / len(families) / len(seeds)
    return total


def bootstrap_table(losses: dict, comparators, n_boot=2000, seed=2026) -> pd.DataFrame:
    rows = []
    for base in comparators:
        for scope, fams, kind in [("macro_held_out", FAMILIES, "held_out"), ("clean", FAMILIES, "clean")] + \
                                 [(f"family_{f}", (f,), "held_out") for f in FAMILIES]:
            c = contribution(losses, base, MAIN, fams, kind)
            est, lo, hi, _ = paired_bootstrap(c, n_boot=n_boot, seed=seed)
            rows.append({"baseline": base, "scope": scope, "delta_nll": est, "ci_low": lo, "ci_high": hi,
                         "excludes_zero": bool(lo > 0 or hi < 0), "n_ids": len(c), "replicates": n_boot})
    return pd.DataFrame(rows)


def seed_effects(df: pd.DataFrame, comparators) -> pd.DataFrame:
    macro = macro_by_seed(df, "nll").pivot(index="model_seed", columns="method", values="nll")
    out = []
    for base in comparators:
        for seed, row in macro.iterrows():
            out.append({"baseline": base, "model_seed": seed, "delta_nll": row[base] - row[MAIN]})
    return pd.DataFrame(out)


def guardrail(df: pd.DataFrame, reference: str = "B4") -> pd.DataFrame:
    c = clean_by_seed(df, "nll").pivot(index="model_seed", columns="method", values="nll")
    diff = c[MAIN] - c[reference]
    return pd.DataFrame({"model_seed": diff.index, "clean_nll_increase_vs_B4": diff.values,
                         "violates_0.02": diff.values > GUARDRAIL_NATS})


def decide(boot: pd.DataFrame, guard: pd.DataFrame) -> dict:
    def row(base, scope="macro_held_out"):
        r = boot[(boot.baseline == base) & (boot.scope == scope)].iloc[0]
        return r

    def verdict(r):
        if r.ci_low > 0:
            return "supported"
        if r.ci_high < 0:
            return "contradicted (QR-ATS worse)"
        return "mixed / not supported (CI includes 0)"

    h1 = row("B4")
    h3 = row("A2")
    fam = boot[(boot.baseline == "B4") & boot.scope.str.startswith("family_")]
    signs = fam.delta_nll.gt(0).sum()
    mean_increase = float(guard["clean_nll_increase_vs_B4"].mean())
    return {
        "H1 (QR-ATS vs B4, macro held-out NLL)": {"delta": h1.delta_nll, "ci": [h1.ci_low, h1.ci_high], "verdict": verdict(h1)},
        "H3 (QR-ATS vs A2 shuffled q)": {"delta": h3.delta_nll, "ci": [h3.ci_low, h3.ci_high], "verdict": verdict(h3)},
        "H2 (heterogeneity vs B4)": {
            "families_with_positive_gain": int(signs), "of": int(len(fam)),
            "families_ci_excludes_zero_positive": int((fam.ci_low > 0).sum()),
            "families_ci_excludes_zero_negative": int((fam.ci_high < 0).sum()),
            "verdict": "consistent gains" if (fam.ci_low > 0).all() else "heterogeneous / partial"},
        "clean_guardrail": {"mean_increase_vs_B4": mean_increase, "limit": GUARDRAIL_NATS,
                            "passed": bool(mean_increase <= GUARDRAIL_NATS),
                            "seeds_violating": int(guard["violates_0.02"].sum())},
        "note": "NLL gains alone do not prove better calibration; read ECE/Brier tables too. No causal claims.",
    }


def case_analysis(df: pd.DataFrame, reference: str = "B4", k: int = 2) -> pd.DataFrame:
    """Rule-based (not cherry-picked): the k best and k worst held-out
    (type, severity) conditions by mean Delta NLL vs ``reference``."""

    h = held_out(df)
    piv = h.pivot_table(index=["corruption_type", "family", "severity"], columns="method",
                        values=["nll", "mean_temperature", "accuracy", "ece"], aggfunc="mean")
    out = pd.DataFrame({
        "delta_nll_vs_" + reference: piv[("nll", reference)] - piv[("nll", MAIN)],
        "nll_" + reference: piv[("nll", reference)], "nll_QRATS": piv[("nll", MAIN)],
        "ece_" + reference: piv[("ece", reference)], "ece_QRATS": piv[("ece", MAIN)],
        "T_" + reference: piv[("mean_temperature", reference)], "T_QRATS": piv[("mean_temperature", MAIN)],
        "accuracy": piv[("accuracy", MAIN)],
    }).reset_index().sort_values("delta_nll_vs_" + reference, ascending=False)
    best = out.head(k).assign(case="largest gain")
    worst = out.tail(k).assign(case="largest loss")
    return pd.concat([best, worst])
