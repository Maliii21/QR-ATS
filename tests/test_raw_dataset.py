
"""Unit and integration tests for RawCIFAR10Dataset."""

import json
from itertools import combinations

import numpy as np
import pytest

import src.data as data_module

from src.contracts import (
    IMAGE_SHAPE,
    NUM_CLASSES,
    SPLIT_COUNTS,
    validate_dataset_record,
)

from src.data import (
    DATA_ROOT,
    MANIFEST_DIR,
    RawCIFAR10Dataset,
    load_split_manifest,
    get_split_records,
)


TRAIN_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

EXPECTED_FIELDS = {
    "source_id",
    "split",
    "label",
    "corruption_type",
    "family",
    "severity",
    "image_rgb",
}


# ==================================================
# Synthetic dataset fixtures
# ==================================================

@pytest.fixture(scope="module")
def manifest_records():

    return load_split_manifest()


@pytest.fixture(scope="module")
def synthetic_cifar(manifest_records):
    """Create a controlled replacement for CIFAR10."""

    class_map = json.loads(
        (MANIFEST_DIR / "class_map.json")
        .read_text(encoding="utf-8")
    )

    classes = [
        class_map[str(index)]
        for index in range(NUM_CLASSES)
    ]

    targets = [0] * 50000

    for record in manifest_records:

        if record["source_id"].startswith("train:"):

            index = int(
                record["source_id"].split(":")[1]
            )

            targets[index] = record["label"]

    # Generate a recognizable image for each source.
    # Broadcasting avoids allocating a full image array.
    values = (
        np.arange(50000, dtype=np.int64) % 256
    ).astype(np.uint8)

    pixels = np.broadcast_to(
        values[:, None, None, None],
        (50000, *IMAGE_SHAPE),
    )

    class SyntheticCIFAR10:

        def __init__(
            self,
            root,
            train=True,
            download=False,
            transform=None,
            target_transform=None,
        ):

            assert train is True

            assert download is False

            assert transform is None

            assert target_transform is None

            self.data = pixels

            self.targets = targets.copy()

            self.classes = classes.copy()

        def __len__(self):

            return len(self.targets)

    return SyntheticCIFAR10


@pytest.fixture
def mock_cifar(
    monkeypatch,
    synthetic_cifar,
):

    monkeypatch.setattr(
        data_module,
        "CIFAR10",
        synthetic_cifar,
    )

    return synthetic_cifar


@pytest.fixture
def raw_dataset(mock_cifar):

    return RawCIFAR10Dataset(
        "calibrator_dev"
    )


# ==================================================
# Dataset size and split selection
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_dataset_length(
    mock_cifar,
    split,
):

    dataset = RawCIFAR10Dataset(split)

    assert len(dataset) == SPLIT_COUNTS[split]


@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_source_ids_match_manifest(
    mock_cifar,
    manifest_records,
    split,
):

    dataset = RawCIFAR10Dataset(split)

    expected = get_split_records(
        manifest_records,
        split,
    )

    expected_ids = tuple(
        record["source_id"]
        for record in expected
    )

    assert dataset.source_ids == expected_ids


def test_all_training_splits_are_disjoint(
    mock_cifar,
):

    source_sets = {}

    for split in TRAIN_SPLITS:

        dataset = RawCIFAR10Dataset(split)

        source_sets[split] = set(
            dataset.source_ids
        )

        assert len(source_sets[split]) == len(
            dataset
        )

    for first, second in combinations(
        TRAIN_SPLITS, 2
    ):

        assert source_sets[first].isdisjoint(
            source_sets[second]
        )

    all_ids = set().union(
        *source_sets.values()
    )

    expected_ids = {
        f"train:{index:05d}"
        for index in range(50000)
    }

    assert all_ids == expected_ids


# ==================================================
# Record contract
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_raw_record_contract(
    mock_cifar,
    split,
):

    dataset = RawCIFAR10Dataset(split)

    record = dataset[0]

    validate_dataset_record(record)

    assert set(record) == EXPECTED_FIELDS

    assert record["split"] == split

    assert record["corruption_type"] == "clean"

    assert record["family"] == "clean"

    assert record["severity"] == 0

    assert record["image_rgb"].shape == IMAGE_SHAPE

    assert record["image_rgb"].dtype == np.uint8

    assert record["image_rgb"].flags.c_contiguous


@pytest.mark.parametrize(
    "position",
    ["first", "middle", "last"],
)
def test_original_source_index_mapping(
    raw_dataset,
    position,
):

    positions = {
        "first": 0,
        "middle": len(raw_dataset) // 2,
        "last": len(raw_dataset) - 1,
    }

    index = positions[position]

    record = raw_dataset[index]

    source_index = int(
        record["source_id"].split(":")[1]
    )

    expected_value = source_index % 256

    expected_image = np.full(
        IMAGE_SHAPE,
        expected_value,
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(
        record["image_rgb"],
        expected_image,
    )

    assert record["source_id"] == (
        raw_dataset.source_ids[index]
    )


def test_label_matches_manifest(
    raw_dataset,
    manifest_records,
):

    expected = get_split_records(
        manifest_records,
        "calibrator_dev",
    )

    for index in (
        0,
        len(raw_dataset) // 2,
        len(raw_dataset) - 1,
    ):

        record = raw_dataset[index]

        assert record["label"] == (
            expected[index]["label"]
        )


# ==================================================
# Image and metadata independence
# ==================================================

def test_returned_images_are_independent(
    raw_dataset,
):

    first = raw_dataset[0]

    second = raw_dataset[0]

    assert not np.shares_memory(
        first["image_rgb"],
        second["image_rgb"],
    )


def test_image_modification_does_not_persist(
    raw_dataset,
):

    original = raw_dataset[0]["image_rgb"].copy()

    modified = raw_dataset[0]

    modified["image_rgb"][:] = (
        255 - modified["image_rgb"]
    )

    recovered = raw_dataset[0]["image_rgb"]

    np.testing.assert_array_equal(
        original,
        recovered,
    )


def test_metadata_modification_does_not_persist(
    raw_dataset,
):

    original = raw_dataset[0]

    modified = raw_dataset[0]

    modified["label"] = (
        original["label"] + 1
    ) % NUM_CLASSES

    modified["family"] = "noise"

    recovered = raw_dataset[0]

    assert recovered["label"] == original["label"]

    assert recovered["family"] == "clean"


def test_repeated_access_is_deterministic(
    raw_dataset,
):

    first = raw_dataset[0]

    second = raw_dataset[0]

    for field in EXPECTED_FIELDS - {"image_rgb"}:

        assert first[field] == second[field]

    np.testing.assert_array_equal(
        first["image_rgb"],
        second["image_rgb"],
    )


# ==================================================
# Index validation
# ==================================================

@pytest.mark.parametrize(
    "index",
    [
        True,
        False,
        np.bool_(True),
        1.5,
        "0",
        None,
    ],
)
def test_invalid_index_type(
    raw_dataset,
    index,
):

    with pytest.raises(TypeError):

        raw_dataset[index]


@pytest.mark.parametrize(
    "index",
    [-1, 1000, 1001],
)
def test_out_of_range_index(
    raw_dataset,
    index,
):

    with pytest.raises(IndexError):

        raw_dataset[index]


def test_numpy_integer_index(
    raw_dataset,
):

    record = raw_dataset[np.int64(0)]

    assert record["source_id"] == (
        raw_dataset.source_ids[0]
    )


# ==================================================
# Access protection
# ==================================================

@pytest.mark.parametrize(
    "split,expected_error",
    [
        ("test", PermissionError),
        ("unknown_split", ValueError),
    ],
)
def test_invalid_split_rejected_before_loading(
    monkeypatch,
    split,
    expected_error,
):

    def forbidden_loader(*args, **kwargs):

        pytest.fail(
            "CIFAR10 must not be loaded."
        )

    monkeypatch.setattr(
        data_module,
        "CIFAR10",
        forbidden_loader,
    )

    with pytest.raises(expected_error):

        RawCIFAR10Dataset(split)


# ==================================================
# Invalid original dataset rejection
# ==================================================

@pytest.mark.parametrize(
    "invalid_case",
    [
        "wrong_size",
        "wrong_shape",
        "wrong_dtype",
        "wrong_array_type",
        "wrong_target_count",
        "wrong_class_map",
        "wrong_label_alignment",
    ],
)
def test_invalid_original_dataset(
    monkeypatch,
    synthetic_cifar,
    manifest_records,
    invalid_case,
):

    selected = get_split_records(
        manifest_records,
        "calibrator_dev",
    )

    source_index = int(
        selected[0]["source_id"].split(":")[1]
    )

    class InvalidCIFAR10(synthetic_cifar):

        def __init__(self, *args, **kwargs):

            super().__init__(*args, **kwargs)

            if invalid_case == "wrong_shape":

                self.data = self.data[:, :, :, :1]

            elif invalid_case == "wrong_dtype":

                self.data = np.broadcast_to(
                    np.float32(0),
                    self.data.shape,
                )

            elif invalid_case == "wrong_array_type":

                self.data = []

            elif invalid_case == "wrong_target_count":

                self.targets.pop()

            elif invalid_case == "wrong_class_map":

                self.classes[0] = "incorrect"

            elif invalid_case == "wrong_label_alignment":

                self.targets[source_index] = (
                    self.targets[source_index] + 1
                ) % NUM_CLASSES

        def __len__(self):

            if invalid_case == "wrong_size":

                return 49999

            return 50000

    monkeypatch.setattr(
        data_module,
        "CIFAR10",
        InvalidCIFAR10,
    )

    with pytest.raises(ValueError):

        RawCIFAR10Dataset("calibrator_dev")


# ==================================================
# Real-data integration tests
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_real_dataset_alignment(
    manifest_records,
    split,
):

    data_directory = (
        DATA_ROOT / "cifar-10-batches-py"
    )

    if not data_directory.is_dir():

        pytest.skip(
            "Local CIFAR-10 dataset is unavailable."
        )

    dataset = RawCIFAR10Dataset(split)

    expected = get_split_records(
        manifest_records,
        split,
    )

    assert len(dataset) == len(expected)

    for index in (
        0,
        len(dataset) // 2,
        len(dataset) - 1,
    ):

        record = dataset[index]

        validate_dataset_record(record)

        assert set(record) == EXPECTED_FIELDS

        assert record["source_id"] == (
            expected[index]["source_id"]
        )

        assert record["label"] == (
            expected[index]["label"]
        )

        source_index = int(
            record["source_id"].split(":")[1]
        )

        original_image = (
            dataset._dataset.data[source_index]
        )

        np.testing.assert_array_equal(
            record["image_rgb"],
            original_image,
        )

        assert not np.shares_memory(
            record["image_rgb"],
            original_image,
        )
