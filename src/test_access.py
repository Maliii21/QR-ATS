"""Locked access to official test images (clean CIFAR-10 test + CIFAR-10-C).

Used only by final test logit extraction and test quality features.
Every entry point calls ``require_lock()`` first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.contracts import CORRUPTION_TO_FAMILY, ContractError
from src.corruptions import CORRUPTION_TYPES, SEVERITIES, load_cifar10c_block
from src.data import DATA_ROOT, load_split_manifest
from src.protocol import require_lock


def _official_test_set(data_root):
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(data_root), train=False, download=False)
    images = np.asarray(dataset.data)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if images.shape != (10000, 32, 32, 3) or images.dtype != np.uint8:
        raise ContractError("Unexpected CIFAR-10 test array.")
    return images, labels


def iter_test_conditions(cifar10c_root, data_root=DATA_ROOT, lock_path=None):
    """Yield (meta, images) for clean test and every CIFAR-10-C block.

    meta: dict of per-row arrays (source_ids, splits, labels,
    corruption_types, families, severities) in official test order.
    """

    if lock_path is None:
        require_lock()
    else:
        require_lock(lock_path)

    manifest = [r for r in load_split_manifest() if r["split"] == "test"]
    manifest.sort(key=lambda r: r["source_id"])
    source_ids = np.array([r["source_id"] for r in manifest])
    manifest_labels = np.array([r["label"] for r in manifest], dtype=np.int64)
    expected = np.array([f"test:{i:05d}" for i in range(10000)])
    if not np.array_equal(source_ids, expected):
        raise ContractError("Test manifest IDs are not test:00000..09999.")

    images, labels = _official_test_set(data_root)
    if not np.array_equal(labels, manifest_labels):
        raise ContractError("Official test labels do not match the manifest.")

    def meta(ctype, sev):
        n = len(source_ids)
        return {
            "source_ids": source_ids,
            "splits": np.full(n, "test"),
            "labels": labels,
            "corruption_types": np.full(n, ctype),
            "families": np.full(n, CORRUPTION_TO_FAMILY[ctype]),
            "severities": np.full(n, sev, dtype=np.int64),
        }

    yield meta("clean", 0), images
    root = Path(cifar10c_root)
    for ctype in CORRUPTION_TYPES:
        for sev in SEVERITIES:
            yield meta(ctype, sev), load_cifar10c_block(root, ctype, sev, labels)
