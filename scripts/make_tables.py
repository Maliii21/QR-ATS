"""Build all result tables from results/per_condition_metrics.csv (one command).

  python -m scripts.make_tables

Writes CSV + LaTeX to results/: table_e1_main, table_family, table_severity,
table_e3_ablation, bootstrap_ci, seed_effects, guardrail, case_analysis,
hypothesis_decisions.json. All numbers come from code; nothing is hand-edited.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.analysis import (
    FAMILIES, METRICS, bootstrap_table, case_analysis, clean_by_seed, decide, family_by_seed,
    guardrail, load_losses, macro_by_seed, mean_sd, seed_effects, severity_by_seed, worst_family_by_seed,
)
from src.baselines import METHOD_LABELS, METHODS

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fmt(mean, sd, digits=4):
    return f"{mean:.{digits}f} ± {sd:.{digits}f}" if pd.notna(sd) else f"{mean:.{digits}f}"


def save(df: pd.DataFrame, out: Path, name: str):
    df.to_csv(out / f"{name}.csv", index=False)
    (out / "latex").mkdir(exist_ok=True)
    (out / "latex" / f"{name}.tex").write_text(df.to_latex(index=False, escape=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--losses", type=Path, default=PROJECT_ROOT / "artifacts" / "eval")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    out = args.results
    df = pd.read_csv(out / "per_condition_metrics.csv")
    seeds = sorted(df.model_seed.unique())
    methods = [m for m in METHODS if m in set(df.method)]

    # E1 main table
    cols = {}
    for metric in METRICS:
        cols[f"macro_{metric}"] = mean_sd(macro_by_seed(df, metric), metric, "method")
    cols["clean_nll"] = mean_sd(clean_by_seed(df, "nll"), "nll", "method")
    cols["clean_ece"] = mean_sd(clean_by_seed(df, "ece"), "ece", "method")
    cols["worst_family_nll"] = mean_sd(worst_family_by_seed(df), "nll", "method")
    rows = []
    for m in methods:
        r = {"method": METHOD_LABELS[m]}
        for name, t in cols.items():
            x = t[t.method == m].iloc[0]
            r[name] = fmt(x["mean"], x["sd"])
        rows.append(r)
    save(pd.DataFrame(rows), out, "table_e1_main")

    # Per-family and per-severity NLL (mean ± SD over seeds)
    fam = family_by_seed(df, "nll")
    fam_t = mean_sd(fam, "nll", ["method", "family"])
    fam_t["value"] = [fmt(a, b) for a, b in zip(fam_t["mean"], fam_t["sd"])]
    piv = fam_t.pivot(index="method", columns="family", values="value").reindex(methods)[list(FAMILIES)]
    piv.index = [METHOD_LABELS[m] for m in piv.index]
    save(piv.reset_index().rename(columns={"index": "method"}), out, "table_family")

    sev = mean_sd(severity_by_seed(df, "nll"), "nll", ["method", "severity"])
    sev["value"] = [fmt(a, b) for a, b in zip(sev["mean"], sev["sd"])]
    piv = sev.pivot(index="method", columns="severity", values="value").reindex(methods)
    piv.index = [METHOD_LABELS[m] for m in piv.index]
    piv.columns = [f"severity_{c}" for c in piv.columns]
    save(piv.reset_index().rename(columns={"index": "method"}), out, "table_severity")

    # Bootstrap CIs (paired, test IDs resampled) vs every comparator
    comparators = [m for m in methods if m != "QRATS"]
    losses = load_losses(args.losses, seeds)
    boot = bootstrap_table(losses, comparators, n_boot=args.n_boot)
    boot.to_csv(out / "bootstrap_ci.csv", index=False)
    seed_effects(df, comparators).to_csv(out / "seed_effects.csv", index=False)
    guard = guardrail(df)
    guard.to_csv(out / "guardrail.csv", index=False)

    # E3 ablation table: gains of QR-ATS over A1-A3 and B4 with parameter counts
    params = pd.read_csv(out / "parameter_counts.csv").set_index("method")["parameters"]
    macro = boot[boot.scope == "macro_held_out"].set_index("baseline")
    e3 = []
    for m in [x for x in ("B4", "A1", "A2", "A3") if x in macro.index]:
        r = macro.loc[m]
        e3.append({"comparison": f"QR-ATS vs {METHOD_LABELS[m]}", "params_comparator": int(params[m]),
                   "params_QRATS": int(params["QRATS"]), "delta_nll": round(r.delta_nll, 5),
                   "ci_95": f"[{r.ci_low:.5f}, {r.ci_high:.5f}]", "ci_excludes_zero": r.excludes_zero})
    save(pd.DataFrame(e3), out, "table_e3_ablation")

    case_analysis(df).to_csv(out / "case_analysis.csv", index=False)
    decisions = decide(boot, guard)
    (out / "hypothesis_decisions.json").write_text(json.dumps(decisions, indent=2, default=float))
    print(pd.read_csv(out / "table_e1_main.csv").to_string(index=False))
    print(json.dumps(decisions, indent=2, default=float))


if __name__ == "__main__":
    main()
