
"""Audit the complete authorized CIFAR-10 data pipeline.

This script verifies full-epoch coverage using real images.
It does not train or evaluate a classifier.
Official test access remains disabled.
"""

import gc
import math
import time

from collections import Counter
from itertools import combinations

import torch

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
)

from src.data import (
    build_dataloader,
    load_dataloader_config,
    load_split_manifest,
    get_split_records,
    validate_model_batch,
)

from src.seed import seed_everything


AUTHORIZED_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

AUDIT_SEED = 42


def require(condition, message):
    """Raise an explicit error if an audit check fails."""

    if not condition:

        raise RuntimeError(message)


def audit_split(
    split,
    manifest,
    settings,
):
    """Audit one complete real-data epoch."""

    started = time.perf_counter()

    print("\n" + "=" * 60)
    print("Auditing split:", split)
    print("=" * 60)

    expected_records = get_split_records(
        manifest,
        split,
    )

    expected_labels = {
        record["source_id"]: record["label"]
        for record in expected_records
    }

    expected_order = [
        record["source_id"]
        for record in expected_records
    ]

    seed_everything(AUDIT_SEED)

    loader = build_dataloader(
        split,
        seed=AUDIT_SEED,
    )

    expected_count = SPLIT_COUNTS[split]

    batch_size = (
        settings["train_batch_size"]
        if split == "classifier_train"
        else settings["evaluation_batch_size"]
    )

    expected_batches = math.ceil(
        expected_count / batch_size
    )

    expected_last_batch = (
        expected_count % batch_size
        or batch_size
    )

    require(
        len(loader.dataset) == expected_count,
        "Unexpected dataset size.",
    )

    require(
        len(loader) == expected_batches,
        "Unexpected DataLoader length.",
    )

    seen_ids = set()

    observed_order = []

    class_counts = Counter()

    batch_count = 0

    processed_images = 0

    last_batch_size = 0

    for batch in loader:

        validate_model_batch(
            batch,
            expected_split=split,
        )

        batch_count += 1

        ids = batch["source_id"]

        labels = batch["label"].tolist()

        last_batch_size = len(ids)

        expected_current_size = (
            expected_last_batch
            if batch_count == expected_batches
            else batch_size
        )

        require(
            last_batch_size == expected_current_size,
            "Unexpected batch size.",
        )

        require(
            batch["image"].device.type == "cpu",
            "Expected CPU tensors.",
        )

        for source_id, label in zip(ids, labels):

            require(
                source_id.startswith("train:"),
                f"Unauthorized source: {source_id}",
            )

            require(
                source_id in expected_labels,
                f"Unexpected source ID: {source_id}",
            )

            require(
                source_id not in seen_ids,
                f"Duplicate source ID: {source_id}",
            )

            require(
                label == expected_labels[source_id],
                f"Label mismatch: {source_id}",
            )

            seen_ids.add(source_id)

            observed_order.append(source_id)

            class_counts[label] += 1

            processed_images += 1

        if (
            batch_count % 50 == 0
            or batch_count == expected_batches
        ):

            print(
                f"Progress: {batch_count}/"
                f"{expected_batches} batches | "
                f"{processed_images}/"
                f"{expected_count} images"
            )

    missing_ids = (
        set(expected_labels) - seen_ids
    )

    require(
        not missing_ids,
        f"Missing source IDs: {len(missing_ids)}",
    )

    require(
        seen_ids == set(expected_labels),
        "Source coverage mismatch.",
    )

    require(
        processed_images == expected_count,
        "Incorrect processed image count.",
    )

    require(
        batch_count == expected_batches,
        "Incorrect processed batch count.",
    )

    require(
        last_batch_size == expected_last_batch,
        "Incorrect final batch size.",
    )

    expected_class_counts = {
        label: expected_count // NUM_CLASSES
        for label in range(NUM_CLASSES)
    }

    require(
        dict(class_counts) == expected_class_counts,
        "Class distribution mismatch.",
    )

    if split == "classifier_train":

        require(
            observed_order != expected_order,
            "Training order was not shuffled.",
        )

        ordering = "Seeded shuffled order"

    else:

        require(
            observed_order == expected_order,
            "Evaluation manifest order mismatch.",
        )

        ordering = "Fixed manifest order"

    elapsed = time.perf_counter() - started

    print("\nAudit results")
    print("-" * 45)

    print("Processed images:", processed_images)
    print("Unique source IDs:", len(seen_ids))
    print("Processed batches:", batch_count)
    print("Last batch size:", last_batch_size)
    print("Missing IDs:", len(missing_ids))
    print("Duplicate IDs: 0")
    print("Label mismatches: 0")
    print("Invalid tensors: 0")
    print("Ordering:", ordering)

    print(
        "Class counts:",
        dict(sorted(class_counts.items())),
    )

    print(f"Elapsed seconds: {elapsed:.2f}")

    print("Split audit: PASSED")

    del loader

    gc.collect()

    return {
        "split": split,
        "source_ids": seen_ids,
        "images": processed_images,
        "batches": batch_count,
        "last_batch_size": last_batch_size,
        "class_counts": dict(class_counts),
        "elapsed_seconds": elapsed,
    }


def main():

    started = time.perf_counter()

    print("QR-ATS Final Data Pipeline Audit")
    print("=" * 60)

    print("Audit seed:", AUDIT_SEED)
    print("PyTorch version:", torch.__version__)
    print("Device: CPU")

    manifest = load_split_manifest()

    settings = load_dataloader_config()

    print("DataLoader settings:", settings)

    results = {}

    for split in AUTHORIZED_SPLITS:

        results[split] = audit_split(
            split,
            manifest,
            settings,
        )

    print("\n" + "=" * 60)
    print("Cross-split isolation")
    print("=" * 60)

    for first, second in combinations(
        AUTHORIZED_SPLITS,
        2,
    ):

        overlap = (
            results[first]["source_ids"]
            & results[second]["source_ids"]
        )

        require(
            not overlap,
            f"Cross-split overlap: {first}, {second}",
        )

        print(
            f"{first} vs {second}: "
            f"{len(overlap)} overlapping IDs"
        )

    all_ids = set().union(
        *(
            result["source_ids"]
            for result in results.values()
        )
    )

    expected_all_ids = {
        f"train:{index:05d}"
        for index in range(50000)
    }

    require(
        all_ids == expected_all_ids,
        "Official training source coverage mismatch.",
    )

    total_images = sum(
        result["images"]
        for result in results.values()
    )

    total_batches = sum(
        result["batches"]
        for result in results.values()
    )

    require(
        total_images == 50000,
        "Incorrect total image count.",
    )

    print("\nChecking official test protection")

    try:

        build_dataloader(
            "test",
            seed=AUDIT_SEED,
        )

    except PermissionError:

        print("Official test access: BLOCKED")

    else:

        raise RuntimeError(
            "Official test access was allowed."
        )

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 60)
    print("FINAL AUDIT SUMMARY")
    print("=" * 60)

    print("Authorized splits:", len(results))
    print("Total processed images:", total_images)
    print("Total unique source IDs:", len(all_ids))
    print("Total processed batches:", total_batches)
    print("Missing source IDs: 0")
    print("Duplicate source IDs: 0")
    print("Cross-split overlaps: 0")
    print("Label mismatches: 0")
    print("Invalid tensors: 0")
    print("Official test images loaded: 0")

    print(f"Total elapsed seconds: {elapsed:.2f}")

    print("\nFINAL DATA PIPELINE AUDIT: PASSED")

    print(
        "No model training or evaluation performed."
    )


if __name__ == "__main__":

    main()
