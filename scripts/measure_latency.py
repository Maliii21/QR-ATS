"""Latency of the QR-ATS pipeline at batch 1 and 512 (warm-up + timed repeats).

  python -m scripts.measure_latency [--checkpoint-root DIR]

Times: quality features (CPU), calibrator scaling (QR-ATS forward + softmax),
and, if a checkpoint root is given, the backbone forward and the total
pipeline. Writes results/latency.csv with hardware info. Uses random images
(latency does not depend on content), never test data.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.baselines import build_model, method_spec
from src.calibration import Standardizer, logit_summary
from src.quality import compute_quality_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def timeit(fn, repeats, warmup=5, sync=None):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "calibration.yaml"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    model = build_model(method_spec("QRATS", cfg)).to(device).eval()
    l_s = Standardizer(np.zeros(13), np.ones(13))
    q_s = Standardizer(np.zeros(6), np.ones(6))
    backbone = norm = None
    if args.checkpoint_root:
        from scripts.extract_condition_logits import Normalizer, load_models

        backbone = load_models(args.checkpoint_root, [42], device)[0][42]
        norm = Normalizer(device)

    rows = []
    rng = np.random.default_rng(0)
    for bs in (1, 512):
        imgs = rng.integers(0, 256, (bs, 32, 32, 3), dtype=np.uint8)
        z = torch.randn(bs, 10, device=device)

        def features():
            return compute_quality_features(imgs)

        q = features()

        @torch.no_grad()
        def scaling():
            l = torch.as_tensor(l_s.transform(logit_summary(z).cpu().numpy()), device=device)
            qq = torch.as_tensor(q_s.transform(q), device=device)
            t, _ = model(l, qq)
            return torch.softmax(z / t[:, None], 1)

        row = {"batch_size": bs, "device": str(device),
               "features_ms": timeit(features, args.repeats),
               "scaling_ms": timeit(scaling, args.repeats, sync=sync)}
        if backbone is not None:
            @torch.no_grad()
            def forward():
                return backbone(norm(imgs))

            @torch.no_grad()
            def total():
                logits = backbone(norm(imgs))
                qf = compute_quality_features(imgs)
                l = torch.as_tensor(l_s.transform(logit_summary(logits).cpu().numpy()), device=device)
                t, _ = model(l, torch.as_tensor(q_s.transform(qf), device=device))
                return torch.softmax(logits / t[:, None], 1)

            row["backbone_ms"] = timeit(forward, args.repeats, sync=sync)
            row["total_pipeline_ms"] = timeit(total, args.repeats, sync=sync)
        row["cpu"] = platform.processor() or platform.machine()
        row["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
        row["torch"] = torch.__version__
        rows.append(row)
        print(row)
    out = PROJECT_ROOT / "results" / "latency.csv"
    out.parent.mkdir(exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
