"""Build Student-2 caches.

Stages
  calib-images   clean + 15 corrupted copies of every calibrator_fit/dev image
                 (80,000 rows) -> artifacts/corruptions/calib_images.npz
  calib-quality  6 quality features for those rows -> artifacts/quality/calib_quality.npz
  test-quality   quality features for official clean test + CIFAR-10-C
                 (760,000 rows) -> artifacts/quality/test_quality.npz
                 REQUIRES the protocol lock.

Usage
  python -m src.build_cache --stage calib-images --workers 2
  python -m src.build_cache --stage calib-quality
  python -m src.build_cache --stage test-quality --cifar10c-root artifacts/CIFAR-10-C
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.cache_io import META_FIELDS, load_cache, save_cache, sha256_file
from src.corruptions import CODE_VERSION, CORRUPTION_BASE_SEED, build_assignment, corrupt_image, corruption_seed
from src.quality import FEATURE_NAMES, compute_quality_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
EXPECTED_CALIB_ROWS = 80000


def _corrupt_job(args):
    image, ctype, sev, seed = args
    return corrupt_image(image, ctype, sev, seed)


def rows_to_meta(rows) -> dict:
    return {
        "source_ids": np.array([r["source_id"] for r in rows]),
        "splits": np.array([r["split"] for r in rows]),
        "labels": np.array([r["label"] for r in rows], dtype=np.int64),
        "corruption_types": np.array([r["corruption_type"] for r in rows]),
        "families": np.array([r["family"] for r in rows]),
        "severities": np.array([r["severity"] for r in rows], dtype=np.int64),
    }


def generate_rows(rows, clean_lookup, workers=1, base_seed=CORRUPTION_BASE_SEED, log_every=10000):
    jobs = [(clean_lookup[r["source_id"]], r["corruption_type"], r["severity"],
             corruption_seed(r["split"], r["source_id"], r["corruption_type"], r["severity"], base_seed))
            for r in rows]
    out = np.empty((len(jobs), 32, 32, 3), dtype=np.uint8)
    start = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            for i, img in enumerate(pool.imap(_corrupt_job, jobs, chunksize=256)):
                out[i] = img
                if (i + 1) % log_every == 0:
                    print(f"  {i + 1}/{len(jobs)} images ({time.time() - start:.0f}s)", flush=True)
    else:
        for i, job in enumerate(jobs):
            out[i] = _corrupt_job(job)
            if (i + 1) % log_every == 0:
                print(f"  {i + 1}/{len(jobs)} images ({time.time() - start:.0f}s)", flush=True)
    return out


def stage_calib_images(args):
    from src.data import RawCIFAR10Dataset, load_split_manifest

    manifest = load_split_manifest()
    rows = build_assignment(manifest)
    if len(rows) != EXPECTED_CALIB_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_CALIB_ROWS} rows, got {len(rows)}.")
    clean_lookup = {}
    for split in ("calibrator_fit", "calibrator_dev"):
        dataset = RawCIFAR10Dataset(split, root=args.data_root)
        for i in range(len(dataset)):
            rec = dataset[i]
            clean_lookup[rec["source_id"]] = rec["image_rgb"]
    print(f"Generating {len(rows)} images with {args.workers} worker(s)...", flush=True)
    images = generate_rows(rows, clean_lookup, workers=args.workers)
    meta = rows_to_meta(rows)
    # Alignment check: clean rows must equal the original images exactly.
    clean = meta["corruption_types"] == "clean"
    for idx in np.flatnonzero(clean):
        if not np.array_equal(images[idx], clean_lookup[meta["source_ids"][idx]]):
            raise RuntimeError("Clean row does not match source image.")
    out = Path(args.output or ARTIFACTS / "corruptions" / "calib_images.npz")
    digest = save_cache(out, meta, "images", images, extra={
        "corruption_code_version": CODE_VERSION,
        "base_seed": CORRUPTION_BASE_SEED,
        "manifest_sha256": sha256_file(PROJECT_ROOT / "manifests" / "split_ids.csv"),
    })
    print(f"Saved {out} ({len(rows)} rows, sha256 {digest[:12]}...)")


def stage_calib_quality(args):
    src = Path(args.input or ARTIFACTS / "corruptions" / "calib_images.npz")
    cache = load_cache(src, "images")
    start = time.time()
    q = compute_quality_features(cache["images"])
    seconds = time.time() - start
    meta = {k: cache[k] for k in META_FIELDS}
    out = Path(args.output or ARTIFACTS / "quality" / "calib_quality.npz")
    digest = save_cache(out, meta, "quality", q, extra={
        "feature_names": list(FEATURE_NAMES),
        "source_images_sha256": sha256_file(src),
        "cpu_seconds_total": round(seconds, 3),
        "cpu_ms_per_image": round(1000 * seconds / len(q), 5),
    })
    print(f"Saved {out} ({len(q)} rows, {1000 * seconds / len(q):.4f} ms/image, sha256 {digest[:12]}...)")


def stage_test_quality(args):
    from src.test_access import iter_test_conditions

    metas, feats = [], []
    start = time.time()
    for meta, images in iter_test_conditions(args.cifar10c_root, data_root=args.data_root):
        metas.append(meta)
        feats.append(compute_quality_features(images))
        print(f"  {meta['corruption_types'][0]} s{meta['severities'][0]} done", flush=True)
    meta = {k: np.concatenate([m[k] for m in metas]) for k in META_FIELDS}
    q = np.concatenate(feats)
    out = Path(args.output or ARTIFACTS / "quality" / "test_quality.npz")
    save_cache(out, meta, "quality", q, extra={"feature_names": list(FEATURE_NAMES),
                                               "cpu_seconds_total": round(time.time() - start, 1)})
    print(f"Saved {out} ({len(q)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["calib-images", "calib-quality", "test-quality"])
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--cifar10c-root", type=Path, default=ARTIFACTS / "CIFAR-10-C")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    {"calib-images": stage_calib_images, "calib-quality": stage_calib_quality,
     "test-quality": stage_test_quality}[args.stage](args)


if __name__ == "__main__":
    main()
