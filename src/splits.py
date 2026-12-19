
"""Deterministic stratified splitting for CIFAR-10."""

import numpy as np

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
    validate_source_id,
    validate_split,
    validate_label,
)

from src.seed import SPLIT_SEED


TRAIN_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)


def validate_labels(
    labels,
    expected_count: int,
) -> np.ndarray:
    """Validate CIFAR-10 labels and class balance."""

    labels = np.asarray(labels)

    if labels.shape != (expected_count,):
        raise ValueError(
            f"Expected {expected_count} labels, "
            f"received shape {labels.shape}."
        )

    if not np.issubdtype(
        labels.dtype, np.integer
    ):
        raise ValueError(
            "Labels must have an integer dtype."
        )

    if np.any(labels < 0) or np.any(
        labels >= NUM_CLASSES
    ):
        raise ValueError(
            "Labels must be between 0 and 9."
        )

    counts = np.bincount(
        labels,
        minlength=NUM_CLASSES,
    )

    expected_per_class = (
        expected_count // NUM_CLASSES
    )

    if not np.all(
        counts == expected_per_class
    ):
        raise ValueError(
            "Unexpected CIFAR-10 class distribution."
        )

    return labels


def create_stratified_splits(
    train_labels,
    seed: int = SPLIT_SEED,
) -> dict:
    """Partition official training indices by class."""

    expected_count = sum(
        SPLIT_COUNTS[name]
        for name in TRAIN_SPLITS
    )

    labels = validate_labels(
        train_labels,
        expected_count,
    )

    rng = np.random.default_rng(seed)

    partitions = {
        name: []
        for name in TRAIN_SPLITS
    }

    for class_id in range(NUM_CLASSES):

        class_indices = np.flatnonzero(
            labels == class_id
        )

        shuffled_indices = rng.permutation(
            class_indices
        )

        start = 0

        for split_name in TRAIN_SPLITS:

            count = (
                SPLIT_COUNTS[split_name]
                // NUM_CLASSES
            )

            end = start + count

            partitions[split_name].extend(
                shuffled_indices[start:end].tolist()
            )

            start = end

        if start != len(class_indices):
            raise RuntimeError(
                "Class allocation is incomplete."
            )

    partitions = {
        name: np.asarray(
            sorted(indices),
            dtype=np.int64,
        )
        for name, indices in partitions.items()
    }

    validate_partitions(
        partitions,
        labels,
    )

    return partitions


def validate_partitions(
    partitions: dict,
    train_labels,
) -> None:
    """Check counts, class balance and disjointness."""

    expected_total = sum(
        SPLIT_COUNTS[name]
        for name in TRAIN_SPLITS
    )

    labels = validate_labels(
        train_labels,
        expected_total,
    )

    if set(partitions) != set(TRAIN_SPLITS):
        raise ValueError(
            "Unexpected training split names."
        )

    seen_indices = set()

    for split_name in TRAIN_SPLITS:

        indices = np.asarray(
            partitions[split_name]
        )

        expected_count = SPLIT_COUNTS[
            split_name
        ]

        if indices.shape != (expected_count,):
            raise ValueError(
                f"Invalid size for {split_name}."
            )

        if not np.issubdtype(
            indices.dtype, np.integer
        ):
            raise ValueError(
                "Split indices must be integers."
            )

        if np.any(indices < 0) or np.any(
            indices >= expected_total
        ):
            raise ValueError(
                "Split index out of range."
            )

        current_indices = set(
            indices.tolist()
        )

        if len(current_indices) != len(indices):
            raise ValueError(
                f"Duplicate indices in {split_name}."
            )

        if seen_indices.intersection(
            current_indices
        ):
            raise ValueError(
                f"Data leakage detected in {split_name}."
            )

        seen_indices.update(
            current_indices
        )

        counts = np.bincount(
            labels[indices],
            minlength=NUM_CLASSES,
        )

        expected_per_class = (
            expected_count // NUM_CLASSES
        )

        if not np.all(
            counts == expected_per_class
        ):
            raise ValueError(
                f"Class imbalance in {split_name}."
            )

    if seen_indices != set(
        range(expected_total)
    ):
        raise ValueError(
            "Training split coverage is incomplete."
        )


def build_manifest_records(
    train_labels,
    test_labels,
    seed: int = SPLIT_SEED,
) -> list[dict]:
    """Build stable source ID, split and label records."""

    train_labels = validate_labels(
        train_labels,
        50000,
    )

    test_labels = validate_labels(
        test_labels,
        SPLIT_COUNTS["test"],
    )

    partitions = create_stratified_splits(
        train_labels,
        seed,
    )

    records = []

    for split_name in TRAIN_SPLITS:

        for index in partitions[split_name]:

            records.append({
                "source_id": f"train:{index:05d}",
                "split": split_name,
                "label": int(train_labels[index]),
            })

    for index, label in enumerate(test_labels):

        records.append({
            "source_id": f"test:{index:05d}",
            "split": "test",
            "label": int(label),
        })

    for record in records:

        validate_source_id(
            record["source_id"]
        )

        validate_split(
            record["source_id"],
            record["split"],
        )

        validate_label(
            record["label"]
        )

    source_ids = {
        record["source_id"]
        for record in records
    }

    if len(records) != 60000:
        raise ValueError(
            "Manifest must contain 60,000 records."
        )

    if len(source_ids) != len(records):
        raise ValueError(
            "Duplicate source identifiers detected."
        )

    return sorted(
        records,
        key=lambda record: (
            record["source_id"].startswith("test:"),
            record["source_id"],
        ),
    )
