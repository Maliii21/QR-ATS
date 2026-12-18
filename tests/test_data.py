
"""Tests for the shared QR-ATS data pipeline."""

import csv
import hashlib
import io
import json
from collections import Counter

import numpy as np
import pytest

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
)

from src.data import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_METADATA_PATH,
    DEFAULT_NORMALIZATION_PATH,
    sha256_file,
    load_split_manifest,
    get_split_records,
    load_normalization,
)


# ==================================================
# Shared fixtures
# ==================================================

@pytest.fixture(scope="module")
def manifest_records():
    return load_split_manifest()


@pytest.fixture
def manifest_copy(tmp_path):

    manifest_path = tmp_path / "split_ids.csv"

    metadata_path = tmp_path / "split_metadata.json"

    manifest_path.write_bytes(
        DEFAULT_MANIFEST_PATH.read_bytes()
    )

    metadata_path.write_bytes(
        DEFAULT_SPLIT_METADATA_PATH.read_bytes()
    )

    return manifest_path, metadata_path


@pytest.fixture
def normalization_copy(tmp_path):

    path = tmp_path / "normalization.json"

    path.write_bytes(
        DEFAULT_NORMALIZATION_PATH.read_bytes()
    )

    return path


def write_json(path, content):
    """Write JSON using stable encoding."""

    path.write_bytes(
        (json.dumps(content, indent=4) + "\n")
        .encode("utf-8")
    )


def refresh_manifest_checksum(
    manifest_path,
    metadata_path,
):
    """Update temporary metadata after deliberate edits."""

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["manifest"]["sha256"] = (
        sha256_file(manifest_path)
    )

    metadata["manifest"]["size_bytes"] = (
        manifest_path.stat().st_size
    )

    write_json(
        metadata_path,
        metadata,
    )


# ==================================================
# File integrity
# ==================================================

def test_sha256_known_content(tmp_path):

    path = tmp_path / "example.txt"

    path.write_bytes(b"abc")

    expected = (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )

    assert sha256_file(path) == expected


def test_sha256_matches_hashlib():

    expected = hashlib.sha256(
        DEFAULT_MANIFEST_PATH.read_bytes()
    ).hexdigest()

    assert sha256_file(
        DEFAULT_MANIFEST_PATH
    ) == expected


def test_missing_file_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        sha256_file(
            tmp_path / "missing.csv"
        )


# ==================================================
# Valid manifest loading
# ==================================================

def test_manifest_total_records(
    manifest_records,
):

    assert len(manifest_records) == 60000


def test_manifest_unique_ids(
    manifest_records,
):

    ids = {
        record["source_id"]
        for record in manifest_records
    }

    assert len(ids) == 60000


def test_manifest_record_schema(
    manifest_records,
):

    for record in manifest_records:

        assert set(record) == {
            "source_id",
            "split",
            "label",
        }

        assert isinstance(
            record["source_id"], str
        )

        assert isinstance(
            record["split"], str
        )

        assert isinstance(
            record["label"], int
        )


def test_manifest_split_distribution(
    manifest_records,
):

    counts = Counter(
        record["split"]
        for record in manifest_records
    )

    assert dict(counts) == SPLIT_COUNTS


@pytest.mark.parametrize(
    "split",
    tuple(SPLIT_COUNTS),
)
def test_manifest_class_balance(
    manifest_records,
    split,
):

    counts = Counter(
        record["label"]
        for record in manifest_records
        if record["split"] == split
    )

    expected = (
        SPLIT_COUNTS[split]
        // NUM_CLASSES
    )

    assert counts == {
        label: expected
        for label in range(NUM_CLASSES)
    }


# ==================================================
# Manifest corruption rejection
# ==================================================

def test_manifest_checksum_mismatch(
    manifest_copy,
):

    manifest_path, metadata_path = (
        manifest_copy
    )

    with manifest_path.open("ab") as file:

        file.write(b"\n")

    with pytest.raises(
        ValueError,
        match="checksum mismatch",
    ):

        load_split_manifest(
            manifest_path,
            metadata_path,
        )


def test_manifest_size_mismatch(
    manifest_copy,
):

    manifest_path, metadata_path = (
        manifest_copy
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["manifest"]["size_bytes"] += 1

    write_json(
        metadata_path,
        metadata,
    )

    with pytest.raises(
        ValueError,
        match="file size mismatch",
    ):

        load_split_manifest(
            manifest_path,
            metadata_path,
        )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "wrong_columns",
        "missing_field",
        "extra_field",
        "invalid_source_id",
        "invalid_label",
        "invalid_split",
        "duplicate_id",
        "missing_record",
        "test_leakage",
        "training_to_test",
    ],
)
def test_invalid_manifest_content(
    manifest_copy,
    invalid_case,
):

    manifest_path, metadata_path = (
        manifest_copy
    )

    with manifest_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        rows = list(csv.reader(file))

    if invalid_case == "wrong_columns":

        rows[0][0] = "image_id"

    elif invalid_case == "missing_field":

        rows[1].pop()

    elif invalid_case == "extra_field":

        rows[1].append("unexpected")

    elif invalid_case == "invalid_source_id":

        rows[1][0] = "train:99999"

    elif invalid_case == "invalid_label":

        rows[1][2] = "10"

    elif invalid_case == "invalid_split":

        rows[1][1] = "unknown_split"

    elif invalid_case == "duplicate_id":

        rows[2][0] = rows[1][0]

    elif invalid_case == "missing_record":

        rows.pop(1)

    elif invalid_case == "test_leakage":

        rows[-1][1] = "classifier_train"

    elif invalid_case == "training_to_test":

        rows[1][1] = "test"

    buffer = io.StringIO(newline="")

    writer = csv.writer(
        buffer,
        lineterminator="\n",
    )

    writer.writerows(rows)

    manifest_path.write_bytes(
        buffer.getvalue().encode("utf-8")
    )

    # Bypass the checksum guard deliberately so that
    # structural validation must detect the corruption.
    refresh_manifest_checksum(
        manifest_path,
        metadata_path,
    )

    with pytest.raises(ValueError):

        load_split_manifest(
            manifest_path,
            metadata_path,
        )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "split_counts",
        "total_records",
        "unique_source_ids",
    ],
)
def test_invalid_split_metadata(
    manifest_copy,
    invalid_case,
):

    manifest_path, metadata_path = (
        manifest_copy
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if invalid_case == "split_counts":

        metadata["split_counts"][
            "classifier_train"
        ] += 1

    elif invalid_case == "total_records":

        metadata["manifest"][
            "total_records"
        ] += 1

    elif invalid_case == "unique_source_ids":

        metadata["manifest"][
            "unique_source_ids"
        ] -= 1

    write_json(
        metadata_path,
        metadata,
    )

    with pytest.raises(ValueError):

        load_split_manifest(
            manifest_path,
            metadata_path,
        )


# ==================================================
# Split selection and isolation
# ==================================================

@pytest.mark.parametrize(
    "split",
    [
        "classifier_train",
        "classifier_val",
        "calibrator_fit",
        "calibrator_dev",
    ],
)
def test_select_authorized_split(
    manifest_records,
    split,
):

    selected = get_split_records(
        manifest_records,
        split,
    )

    assert len(selected) == (
        SPLIT_COUNTS[split]
    )

    assert all(
        record["split"] == split
        for record in selected
    )

    assert all(
        record["source_id"].startswith("train:")
        for record in selected
    )


def test_test_access_blocked_by_default(
    manifest_records,
):

    with pytest.raises(PermissionError):

        get_split_records(
            manifest_records,
            "test",
        )


def test_explicit_test_metadata_selection(
    manifest_records,
):

    selected = get_split_records(
        manifest_records,
        "test",
        allow_test=True,
    )

    assert len(selected) == 10000

    assert all(
        record["source_id"].startswith("test:")
        for record in selected
    )

    assert all(
        record["split"] == "test"
        for record in selected
    )


def test_unknown_split_rejected(
    manifest_records,
):

    with pytest.raises(ValueError):

        get_split_records(
            manifest_records,
            "unknown_split",
        )


def test_incomplete_split_rejected(
    manifest_records,
):

    incomplete = [
        record
        for record in manifest_records
        if record["split"] != "calibrator_dev"
    ]

    with pytest.raises(ValueError):

        get_split_records(
            incomplete,
            "calibrator_dev",
        )


def test_duplicate_selected_record_rejected(
    manifest_records,
):

    selected = get_split_records(
        manifest_records,
        "calibrator_dev",
    )

    selected[1] = selected[0].copy()

    with pytest.raises(ValueError):

        get_split_records(
            selected,
            "calibrator_dev",
        )


def test_selected_records_are_independent(
    manifest_records,
):

    selected = get_split_records(
        manifest_records,
        "classifier_train",
    )

    original = selected[0].copy()

    selected[0]["label"] = (
        original["label"] + 1
    ) % NUM_CLASSES

    selected_again = get_split_records(
        manifest_records,
        "classifier_train",
    )

    assert selected_again[0] == original


# ==================================================
# Valid normalization loading
# ==================================================

def test_normalization_returns_tuples():

    mean, std = load_normalization()

    assert isinstance(mean, tuple)

    assert isinstance(std, tuple)

    assert len(mean) == 3

    assert len(std) == 3

    assert all(
        isinstance(value, float)
        for value in mean + std
    )


def test_normalization_matches_saved_metadata():

    metadata = json.loads(
        DEFAULT_NORMALIZATION_PATH.read_text(
            encoding="utf-8"
        )
    )

    mean, std = load_normalization()

    np.testing.assert_array_equal(
        mean,
        metadata["mean"],
    )

    np.testing.assert_array_equal(
        std,
        metadata["std"],
    )


# ==================================================
# Invalid normalization rejection
# ==================================================

@pytest.mark.parametrize(
    "field,invalid_value",
    [
        ("dataset", "CIFAR-100"),
        ("source_split", "classifier_val"),
        ("num_images", 50000),
        ("pixels_per_channel", 1),
        ("channel_order", ["B", "G", "R"]),
        ("input_range", [0, 255]),
        ("augmentation_applied", True),
        ("standard_deviation", "sample"),
        ("raw_dtype", "float32"),
        ("accumulation_dtype", "float32"),
        ("model_input_dtype", "float64"),
        ("split_manifest_sha256", "invalid"),
        ("mean", [0.5, 0.5]),
        ("std", [0.2, 0.2]),
        ("mean", [float("nan"), 0.5, 0.5]),
        ("std", [float("inf"), 0.2, 0.2]),
        ("mean", [-0.1, 0.5, 0.5]),
        ("mean", [1.1, 0.5, 0.5]),
        ("std", [0.0, 0.2, 0.2]),
        ("std", [-0.1, 0.2, 0.2]),
        ("std", [0.6, 0.2, 0.2]),
    ],
)
def test_invalid_normalization_metadata(
    normalization_copy,
    field,
    invalid_value,
):

    metadata = json.loads(
        normalization_copy.read_text(
            encoding="utf-8"
        )
    )

    metadata[field] = invalid_value

    write_json(
        normalization_copy,
        metadata,
    )

    with pytest.raises(ValueError):

        load_normalization(
            normalization_path=normalization_copy,
        )


def test_normalization_rejects_modified_manifest(
    manifest_copy,
):

    manifest_path, _ = manifest_copy

    with manifest_path.open("ab") as file:

        file.write(b"\n")

    with pytest.raises(
        ValueError,
        match="manifest checksum mismatch",
    ):

        load_normalization(
            manifest_path=manifest_path,
        )
