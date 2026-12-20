"""Download and verify the official CIFAR-10-C arrays (Hendrycks & Dietterich, 2019).

Source: https://zenodo.org/records/2535967  (CC BY 4.0). ~2.9 GB tar.
Extracts to artifacts/CIFAR-10-C/ (outside Git) and writes per-file SHA256s
to manifests/cifar10c_metadata.json.

  python -m scripts.download_cifar10c                 # download + verify + extract
  python -m scripts.download_cifar10c --archive X.tar # use an existing archive
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from src.corruptions import CIFAR10C_MD5, CIFAR10C_URL, CORRUPTION_TYPES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=ARTIFACTS / "CIFAR-10-C.tar")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.archive.exists():
        print(f"Downloading {CIFAR10C_URL} ...", flush=True)
        urllib.request.urlretrieve(CIFAR10C_URL, args.archive)
    md5 = file_hash(args.archive, "md5")
    if md5 != CIFAR10C_MD5:
        raise SystemExit(f"MD5 mismatch: {md5} (expected {CIFAR10C_MD5}). Re-download the archive.")
    print("MD5 OK", flush=True)

    root = args.out / "CIFAR-10-C"
    if not (root / "labels.npy").exists():
        with tarfile.open(args.archive) as tar:
            tar.extractall(args.out, filter="data")

    files = {}
    for name in [*CORRUPTION_TYPES, "labels"]:
        path = root / f"{name}.npy"
        arr = np.load(path, mmap_mode="r")
        expected = (50000,) if name == "labels" else (50000, 32, 32, 3)
        if arr.shape != expected:
            raise SystemExit(f"{name}.npy has shape {arr.shape}, expected {expected}")
        files[path.name] = file_hash(path, "sha256")
        print(f"  {path.name} OK", flush=True)

    meta = {"source": CIFAR10C_URL, "archive_md5": md5, "licence": "CC BY 4.0",
            "citation": "Hendrycks & Dietterich, ICLR 2019", "files_sha256": files}
    (PROJECT_ROOT / "manifests" / "cifar10c_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"CIFAR-10-C ready in {root}")


if __name__ == "__main__":
    main()
