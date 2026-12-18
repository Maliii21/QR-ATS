
"""Tests for deterministic CIFAR-10 dataset splitting."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
)

from src.seed import SPLIT_SEED

from src.splits import (
    TRAIN_SPLITS,
    validate_labels,
    create_stratified_splits,
    validate_partitions,
    build_manifest_records,
)


# ==================================================
# Shared test fixtures
# ==================================================

@pytest.fixture(scope="module")
def train_labels():
    return np.repeat(
        np.arange(NUM_CLASSES),
        5000,
    )


@pytest.fixture(scope="module")
def test_labels():
    return np.repeat(
        np.arange(NUM_CLASSES),
        1000,
    )


@pytest.fixture(scope="module")
def partitions(train_labels):
    return create_stratified_splits(
        train_labels,
        seed=SPLIT_SEED,
    )


@pytest.fixture(scope="module")
def manifest_records(train_labels, test_labels):
    return build_manifest_records(
        train_labels,
        test_labels,
        seed=SPLIT_SEED,
    )


def copy_partitions(partitions):
    """Copy arrays before deliberately modifying them."""

    return {
        name: indices.copy()
        for name, indices in partitions.items()
    }


# ==================================================
# Label validation
# ==================================================

def test_valid_training_labels(train_labels):
    result = validate_labels(
        train_labels,
        50000,
    )

    np.testing.assert_array_equal(
        result,
        train_labels,
    )


def test_valid_test_labels(test_labels):
    result = validate_labels(
        test_labels,
        10000,
    )

    np.testing.assert_array_equal(
        result,
        test_labels,
    )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "wrong_count",
        "wrong_shape",
        "float_dtype",
        "negative_label",
        "out_of_range_label",
        "class_imbalance",
        "boolean_dtype",
    ],
)
def test_invalid_labels(
    train_labels,
    invalid_case,
):
    labels = train_labels.copy()

    if invalid_case == "wrong_count":
        labels = labels[:-1]

    elif invalid_case == "wrong_shape":
        labels = labels.reshape(-1, 1)

    elif invalid_case == "float_dtype":
        labels = labels.astype(np.float32)

    elif invalid_case == "negative_label":
        labels[0] = -1

    elif invalid_case == "out_of_range_label":
        labels[0] = NUM_CLASSES

    elif invalid_case == "class_imbalance":
        labels[0] = 1

    elif invalid_case == "boolean_dtype":
        labels = labels.astype(bool)

    with pytest.raises(ValueError):
        validate_labels(labels, 50000)


# ==================================================
# Stratified split validation
# ==================================================

def test_split_names(partitions):
    assert set(partitions) == set(TRAIN_SPLITS)


@pytest.mark.parametrize(
    "split_name",
    TRAIN_SPLITS,
)
def test_split_sizes(partitions, split_name):
    assert len(
        partitions[split_name]
    ) == SPLIT_COUNTS[split_name]


@pytest.mark.parametrize(
    "split_name",
    TRAIN_SPLITS,
)
def test_split_class_balance(
    partitions,
    train_labels,
    split_name,
):
    indices = partitions[split_name]

    counts = np.bincount(
        train_labels[indices],
        minlength=NUM_CLASSES,
    )

    expected = (
        SPLIT_COUNTS[split_name]
        // NUM_CLASSES
    )

    assert np.all(counts == expected)


@pytest.mark.parametrize(
    "split_name",
    TRAIN_SPLITS,
)
def test_unique_indices_within_split(
    partitions,
    split_name,
):
    indices = partitions[split_name]

    assert len(np.unique(indices)) == len(indices)


@pytest.mark.parametrize(
    "first_split,second_split",
    list(combinations(TRAIN_SPLITS, 2)),
)
def test_pairwise_split_disjointness(
    partitions,
    first_split,
    second_split,
):
    overlap = np.intersect1d(
        partitions[first_split],
        partitions[second_split],
    )

    assert overlap.size == 0


def test_complete_training_coverage(partitions):
    all_indices = np.concatenate(
        list(partitions.values())
    )

    np.testing.assert_array_equal(
        np.sort(all_indices),
        np.arange(50000),
    )


def test_reproducible_splits(
    train_labels,
    partitions,
):
    repeated = create_stratified_splits(
        train_labels,
        seed=SPLIT_SEED,
    )

    for split_name in TRAIN_SPLITS:
        np.testing.assert_array_equal(
            partitions[split_name],
            repeated[split_name],
        )


def test_different_seed_changes_splits(
    train_labels,
    partitions,
):
    different = create_stratified_splits(
        train_labels,
        seed=SPLIT_SEED + 1,
    )

    assert any(
        not np.array_equal(
            partitions[name],
            different[name],
        )
        for name in TRAIN_SPLITS
    )

    validate_partitions(
        different,
        train_labels,
    )


# ==================================================
# Invalid partition rejection
# ==================================================

def test_valid_partitions(
    partitions,
    train_labels,
):
    validate_partitions(
        partitions,
        train_labels,
    )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "missing_split",
        "extra_split",
        "wrong_size",
        "wrong_shape",
        "float_indices",
        "negative_index",
        "out_of_range_index",
        "duplicate_index",
        "cross_split_overlap",
        "class_imbalance",
    ],
)
def test_invalid_partitions(
    partitions,
    train_labels,
    invalid_case,
):
    broken = copy_partitions(partitions)

    if invalid_case == "missing_split":
        del broken["calibrator_dev"]

    elif invalid_case == "extra_split":
        broken["unexpected"] = np.array([0])

    elif invalid_case == "wrong_size":
        broken["classifier_train"] = (
            broken["classifier_train"][:-1]
        )

    elif invalid_case == "wrong_shape":
        broken["classifier_train"] = (
            broken["classifier_train"].reshape(-1, 1)
        )

    elif invalid_case == "float_indices":
        broken["classifier_train"] = (
            broken["classifier_train"].astype(
                np.float32
            )
        )

    elif invalid_case == "negative_index":
        broken["classifier_train"][0] = -1

    elif invalid_case == "out_of_range_index":
        broken["classifier_train"][0] = 50000

    elif invalid_case == "duplicate_index":
        broken["classifier_train"][0] = (
            broken["classifier_train"][1]
        )

    elif invalid_case == "cross_split_overlap":
        # Insert an index belonging to another split.
        # Select the same class to preserve balance.
        target = broken["calibrator_fit"]

        source = broken["classifier_train"]

        label = train_labels[target[0]]

        matching = source[
            train_labels[source] == label
        ]

        target[0] = matching[0]

    elif invalid_case == "class_imbalance":
        # Swap two indices from different classes.
        # Preserve uniqueness, sizes and coverage.
        first = broken["classifier_train"]
        second = broken["classifier_val"]

        first_label = train_labels[first[0]]

        position = np.flatnonzero(
            train_labels[second] != first_label
        )[0]

        first[0], second[position] = (
            second[position],
            first[0],
        )

    with pytest.raises(ValueError):
        validate_partitions(
            broken,
            train_labels,
        )


# ==================================================
# Manifest integrity
# ==================================================

def test_manifest_total_count(manifest_records):
    assert len(manifest_records) == 60000


def test_manifest_unique_source_ids(
    manifest_records,
):
    ids = [
        record["source_id"]
        for record in manifest_records
    ]

    assert len(set(ids)) == 60000


def test_manifest_split_counts(
    manifest_records,
):
    counts = Counter(
        record["split"]
        for record in manifest_records
    )

    assert dict(counts) == SPLIT_COUNTS


def test_manifest_required_fields(
    manifest_records,
):
    for record in manifest_records:
        assert set(record) == {
            "source_id",
            "split",
            "label",
        }


def test_manifest_source_id_coverage(
    manifest_records,
):
    expected_ids = {
        f"train:{index:05d}"
        for index in range(50000)
    }

    expected_ids.update({
        f"test:{index:05d}"
        for index in range(10000)
    })

    actual_ids = {
        record["source_id"]
        for record in manifest_records
    }

    assert actual_ids == expected_ids


def test_manifest_label_alignment(
    manifest_records,
    train_labels,
    test_labels,
):
    for record in manifest_records:

        origin, index = (
            record["source_id"].split(":")
        )

        index = int(index)

        labels = (
            train_labels
            if origin == "train"
            else test_labels
        )

        assert record["label"] == int(
            labels[index]
        )


@pytest.mark.parametrize(
    "split_name",
    tuple(SPLIT_COUNTS),
)
def test_manifest_class_balance(
    manifest_records,
    split_name,
):
    counts = Counter(
        record["label"]
        for record in manifest_records
        if record["split"] == split_name
    )

    expected = (
        SPLIT_COUNTS[split_name]
        // NUM_CLASSES
    )

    assert counts == {
        label: expected
        for label in range(NUM_CLASSES)
    }


def test_manifest_test_isolation(
    manifest_records,
):
    for record in manifest_records:

        if record["source_id"].startswith("test:"):
            assert record["split"] == "test"

        else:
            assert record["split"] in TRAIN_SPLITS


def test_manifest_partition_alignment(
    manifest_records,
    partitions,
):
    for split_name in TRAIN_SPLITS:

        expected_ids = {
            f"train:{index:05d}"
            for index in partitions[split_name]
        }

        actual_ids = {
            record["source_id"]
            for record in manifest_records
            if record["split"] == split_name
        }

        assert actual_ids == expected_ids


def test_manifest_order(manifest_records):
    expected_ids = [
        f"train:{index:05d}"
        for index in range(50000)
    ]

    expected_ids.extend(
        f"test:{index:05d}"
        for index in range(10000)
    )

    actual_ids = [
        record["source_id"]
        for record in manifest_records
    ]

    assert actual_ids == expected_ids


def test_manifest_reproducibility(
    manifest_records,
    train_labels,
    test_labels,
):
    repeated = build_manifest_records(
        train_labels,
        test_labels,
        seed=SPLIT_SEED,
    )

    assert repeated == manifest_records
