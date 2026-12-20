"""Student-2 data-quality report and degradation examples (fit/dev data only).

  python -m scripts.make_quality_report

Writes
  figures/degradation_examples.png      one source image per type, severities 1-5
  figures/quality_by_family.png         feature distributions per family
  results/s2_quality_report.md          counts, alignment checks, feature stats, CPU cost
  results/s2_quality_by_condition.csv   mean quality feature per type/severity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cache_io import align_to, load_cache
from src.corruptions import CORRUPTION_TYPES, corrupt_image, corruption_seed
from src.quality import FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ART = PROJECT_ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, default=ART / "corruptions" / "calib_images.npz")
    parser.add_argument("--quality", type=Path, default=ART / "quality" / "calib_quality.npz")
    args = parser.parse_args()
    (PROJECT_ROOT / "figures").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)

    imgs = load_cache(args.images, "images")
    qual = load_cache(args.quality, "quality")
    pos = align_to(imgs, qual)
    q = qual["quality"][pos]
    meta = pd.DataFrame({k: np.asarray(imgs[k]) for k in
                         ("source_ids", "splits", "labels", "corruption_types", "families", "severities")})

    # Degradation grid: same clean dev image, regenerated at every severity for display only.
    clean_idx = np.flatnonzero((meta.corruption_types == "clean") & (meta.splits == "calibrator_dev"))[3]
    src = imgs["images"][clean_idx]
    sid = meta.source_ids[clean_idx]
    fig, axes = plt.subplots(len(CORRUPTION_TYPES), 6, figsize=(6.5, 16))
    for r, t in enumerate(CORRUPTION_TYPES):
        axes[r, 0].imshow(src)
        axes[r, 0].set_ylabel(t, rotation=0, ha="right", va="center", fontsize=7)
        for s in range(1, 6):
            axes[r, s].imshow(corrupt_image(src, t, s, corruption_seed("calibrator_dev", sid, t, s)))
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    for s, ax in enumerate(axes[0]):
        ax.set_title("clean" if s == 0 else f"s{s}", fontsize=8)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "degradation_examples.png", dpi=160)
    plt.close(fig)

    qdf = pd.concat([meta, pd.DataFrame(q, columns=FEATURE_NAMES)], axis=1)
    fams = ["clean", "noise", "blur", "weather", "digital"]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for ax, f in zip(axes.ravel(), FEATURE_NAMES):
        ax.boxplot([qdf.loc[qdf.families == fam, f] for fam in fams], showfliers=False)
        ax.set_xticks(range(1, 6), fams, fontsize=8)
        ax.set_title(f)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "figures" / "quality_by_family.png", dpi=160)
    plt.close(fig)

    by_cond = qdf.groupby(["families", "corruption_types", "severities"])[list(FEATURE_NAMES)].mean()
    by_cond.round(5).to_csv(PROJECT_ROOT / "results" / "s2_quality_by_condition.csv")

    counts = meta.groupby(["splits", "corruption_types"]).size().unstack(0)
    sev_counts = meta[meta.corruption_types != "clean"].groupby(["splits", "severities"]).size().unstack(0)
    sidecar = json.loads(args.quality.with_suffix(".json").read_text())
    lines = [
        "# Student 2 data-quality report (calibrator fit/dev only)", "",
        f"- Rows: {len(meta)} (expected 80,000); unique keys checked on load.",
        f"- Splits: {meta.splits.value_counts().to_dict()}",
        f"- Source images: {meta.source_ids.nunique()}; test IDs present: {int(meta.source_ids.str.startswith('test:').sum())}",
        f"- Quality features finite: {bool(np.isfinite(q).all())}; dtype {q.dtype}",
        f"- Quality CPU cost: {sidecar.get('cpu_ms_per_image', 'n/a')} ms/image (vectorised NumPy)",
        "- Labels/split/family of quality rows aligned to image rows by key (not row order).",
        "", "## Rows per corruption type", "", counts.to_markdown(), "",
        "## Corrupted rows per severity", "", sev_counts.to_markdown(), "",
        "## Feature mean ± std by family", "",
        qdf.groupby("families")[list(FEATURE_NAMES)].agg(["mean", "std"]).round(4).to_markdown(), "",
        "Quality features describe degradations; they are not ground-truth correctness signals.",
    ]
    (PROJECT_ROOT / "results" / "s2_quality_report.md").write_text("\n".join(lines))
    print("Wrote results/s2_quality_report.md and figures/degradation_examples.png")


if __name__ == "__main__":
    main()
