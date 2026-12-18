
"""Tests for the model-ready CIFAR-10 dataset."""

import numpy as np
import pytest
import torch

import src.data as data_module

from src.contracts import (
    ContractError,
    IMAGE_SHAPE,
    SPLIT_COUNTS,
)

from src.data import (
    DATA_ROOT,
    MODEL_RECORD_FIELDS,
    ModelReadyCIFAR10Dataset,
    load_split_manifest,
    get_split_records,
    validate_model_record,
    build_transform,
    transform_image,
)


TRAIN_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

EVALUATION_SPLITS = (
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

METADATA_FIELDS = (
    "source_id",
    "split",
    "label",
    "corruption_type",
    "family",
    "severity",
)

EXPECTED_FIELDS = {
    *METADATA_FIELDS,
    "image",
}


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture(scope="module")
def manifest_records():

    return load_split_manifest()


@pytest.fixture(autouse=True)
def isolated_cpu_rng():

    with torch.random.fork_rng(devices=[]):

        yield


@pytest.fixture
def mock_raw_dataset(
    monkeypatch,
    manifest_records,
):
    """Replace the raw dataset with controlled records."""

    class SyntheticRawDataset:

        def __init__(
            self,
            split,
            root,
            manifest_path,
            metadata_path,
        ):

            self.split = split

            self.records = get_split_records(
                manifest_records,
                split,
            )

        def __len__(self):

            return len(self.records)

        @property
        def source_ids(self):

            return tuple(
                record["source_id"]
                for record in self.records
            )

        def __getitem__(self, index):

            if (
                isinstance(index, (bool, np.bool_))
                or not isinstance(
                    index,
                    (int, np.integer),
                )
            ):

                raise TypeError(
                    "Index must be an integer."
                )

            if not 0 <= index < len(self):

                raise IndexError(
                    "Index out of range."
                )

            metadata = self.records[index]

            source_index = int(
                metadata["source_id"].split(":")[1]
            )

            rng = np.random.default_rng(
                source_index
            )

            image = rng.integers(
                0,
                256,
                size=IMAGE_SHAPE,
                dtype=np.uint8,
            )

            return {
                **metadata,
                "corruption_type": "clean",
                "family": "clean",
                "severity": 0,
                "image_rgb": image,
            }

    monkeypatch.setattr(
        data_module,
        "RawCIFAR10Dataset",
        SyntheticRawDataset,
    )

    return SyntheticRawDataset


@pytest.fixture
def model_dataset(mock_raw_dataset):

    return ModelReadyCIFAR10Dataset(
        "calibrator_dev"
    )


@pytest.fixture
def valid_model_record():

    return {
        "source_id": "train:00000",
        "split": "classifier_train",
        "label": 6,
        "corruption_type": "clean",
        "family": "clean",
        "severity": 0,
        "image": torch.zeros(
            (3, 32, 32),
            dtype=torch.float32,
        ),
    }


# ==================================================
# Dataset size and source identifiers
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_model_dataset_length(
    mock_raw_dataset,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    assert len(dataset) == SPLIT_COUNTS[split]


@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_model_dataset_source_ids(
    mock_raw_dataset,
    manifest_records,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    expected = get_split_records(
        manifest_records,
        split,
    )

    assert dataset.source_ids == tuple(
        record["source_id"]
        for record in expected
    )


def test_all_source_ids_are_disjoint(
    mock_raw_dataset,
):

    all_ids = set()

    for split in TRAIN_SPLITS:

        dataset = ModelReadyCIFAR10Dataset(split)

        ids = set(dataset.source_ids)

        assert len(ids) == len(dataset)

        assert all_ids.isdisjoint(ids)

        all_ids.update(ids)

    assert all_ids == {
        f"train:{index:05d}"
        for index in range(50000)
    }


# ==================================================
# Model-ready record contract
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_model_record_contract(
    mock_raw_dataset,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    record = dataset[0]

    validate_model_record(record)

    assert set(record) == EXPECTED_FIELDS

    assert record["split"] == split

    assert record["family"] == "clean"

    assert record["corruption_type"] == "clean"

    assert record["severity"] == 0

    assert record["image"].shape == (3, 32, 32)

    assert record["image"].dtype == torch.float32

    assert record["image"].is_contiguous()

    assert torch.isfinite(record["image"]).all()

    assert "image_rgb" not in record


@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_metadata_preservation(
    mock_raw_dataset,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    raw_record = dataset._raw_dataset[0]

    model_record = dataset[0]

    for field in METADATA_FIELDS:

        assert model_record[field] == (
            raw_record[field]
        )


@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_transform_alignment(
    mock_raw_dataset,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    raw_record = dataset._raw_dataset[0]

    torch.random.default_generator.manual_seed(42)

    actual = dataset[0]["image"]

    torch.random.default_generator.manual_seed(42)

    expected = transform_image(
        raw_record["image_rgb"],
        build_transform(split),
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=1e-6,
    )


# ==================================================
# Determinism and independence
# ==================================================

@pytest.mark.parametrize(
    "split",
    EVALUATION_SPLITS,
)
def test_evaluation_determinism(
    mock_raw_dataset,
    split,
):

    dataset = ModelReadyCIFAR10Dataset(split)

    first = dataset[0]["image"]

    second = dataset[0]["image"]

    assert torch.equal(first, second)


def test_training_seed_reproducibility(
    mock_raw_dataset,
):

    dataset = ModelReadyCIFAR10Dataset(
        "classifier_train"
    )

    torch.random.default_generator.manual_seed(42)

    first = dataset[0]["image"]

    torch.random.default_generator.manual_seed(42)

    second = dataset[0]["image"]

    assert torch.equal(first, second)


def test_returned_tensors_are_independent(
    model_dataset,
):

    first = model_dataset[0]["image"]

    second = model_dataset[0]["image"]

    assert first.data_ptr() != second.data_ptr()

    expected = second.clone()

    first.zero_()

    torch.testing.assert_close(
        second,
        expected,
        rtol=0,
        atol=0,
    )


def test_returned_metadata_is_independent(
    model_dataset,
):

    first = model_dataset[0]

    original_label = first["label"]

    first["label"] = (
        original_label + 1
    ) % 10

    first["family"] = "noise"

    recovered = model_dataset[0]

    assert recovered["label"] == original_label

    assert recovered["family"] == "clean"


def test_transform_does_not_modify_raw_record(
    model_dataset,
    monkeypatch,
):

    raw_record = model_dataset._raw_dataset[0]

    original = raw_record["image_rgb"].copy()

    def return_same_record(self, index):

        return raw_record

    monkeypatch.setattr(
        type(model_dataset._raw_dataset),
        "__getitem__",
        return_same_record,
    )

    result = model_dataset[0]

    result["image"].zero_()

    np.testing.assert_array_equal(
        raw_record["image_rgb"],
        original,
    )


# ==================================================
# Index validation
# ==================================================

@pytest.mark.parametrize(
    "index",
    [True, 1.5, "0", None],
)
def test_invalid_index_type(
    model_dataset,
    index,
):

    with pytest.raises(TypeError):

        model_dataset[index]


@pytest.mark.parametrize(
    "index",
    [-1, 1000, 1001],
)
def test_invalid_index_range(
    model_dataset,
    index,
):

    with pytest.raises(IndexError):

        model_dataset[index]


def test_numpy_integer_index(
    model_dataset,
):

    record = model_dataset[np.int64(0)]

    assert record["source_id"] == (
        model_dataset.source_ids[0]
    )


# ==================================================
# Access and split isolation
# ==================================================

@pytest.mark.parametrize(
    "split,error",
    [
        ("test", PermissionError),
        ("unknown_split", ValueError),
    ],
)
def test_unauthorized_split_rejected(
    monkeypatch,
    split,
    error,
):

    def forbidden_call(*args, **kwargs):

        pytest.fail(
            "Unauthorized split reached a dependency."
        )

    monkeypatch.setattr(
        data_module,
        "RawCIFAR10Dataset",
        forbidden_call,
    )

    monkeypatch.setattr(
        data_module,
        "build_transform",
        forbidden_call,
    )

    with pytest.raises(error):

        ModelReadyCIFAR10Dataset(split)


def test_wrong_split_record_rejected(
    model_dataset,
    monkeypatch,
):

    record = model_dataset._raw_dataset[0]

    record["split"] = "classifier_train"

    def wrong_record(self, index):

        return record

    monkeypatch.setattr(
        type(model_dataset._raw_dataset),
        "__getitem__",
        wrong_record,
    )

    with pytest.raises(
        ValueError,
        match="split",
    ):

        model_dataset[0]


def test_invalid_raw_record_rejected(
    model_dataset,
    monkeypatch,
):

    record = model_dataset._raw_dataset[0]

    del record["family"]

    def invalid_record(self, index):

        return record

    monkeypatch.setattr(
        type(model_dataset._raw_dataset),
        "__getitem__",
        invalid_record,
    )

    with pytest.raises(ContractError):

        model_dataset[0]


# ==================================================
# Model record validation
# ==================================================

def test_valid_model_record(
    valid_model_record,
):

    assert MODEL_RECORD_FIELDS == EXPECTED_FIELDS

    validate_model_record(valid_model_record)


@pytest.mark.parametrize(
    "field",
    sorted(EXPECTED_FIELDS),
)
def test_missing_model_record_field(
    valid_model_record,
    field,
):

    del valid_model_record[field]

    with pytest.raises(ValueError):

        validate_model_record(
            valid_model_record
        )


def test_unexpected_model_record_field(
    valid_model_record,
):

    valid_model_record["image_rgb"] = np.zeros(
        IMAGE_SHAPE,
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):

        validate_model_record(
            valid_model_record
        )


@pytest.mark.parametrize(
    "invalid_record",
    [None, [], "record"],
)
def test_invalid_model_record_type(
    invalid_record,
):

    with pytest.raises(TypeError):

        validate_model_record(
            invalid_record
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("label", -1),
        ("label", 10),
        ("source_id", "invalid"),
        ("family", "noise"),
        ("severity", 1),
        ("corruption_type", "unknown"),
    ],
)
def test_invalid_model_metadata(
    valid_model_record,
    field,
    value,
):

    valid_model_record[field] = value

    with pytest.raises(ContractError):

        validate_model_record(
            valid_model_record
        )


@pytest.mark.parametrize(
    "image,error",
    [
        (
            np.zeros(
                (3, 32, 32),
                dtype=np.float32,
            ),
            TypeError,
        ),
        (
            torch.zeros((32, 32, 3)),
            ValueError,
        ),
        (
            torch.zeros(
                (3, 32, 32),
                dtype=torch.float64,
            ),
            ValueError,
        ),
        (
            torch.full(
                (3, 32, 32),
                float("nan"),
            ),
            ValueError,
        ),
        (
            torch.full(
                (3, 32, 32),
                float("inf"),
            ),
            ValueError,
        ),
    ],
)
def test_invalid_model_record_image(
    valid_model_record,
    image,
    error,
):

    valid_model_record["image"] = image

    with pytest.raises(error):

        validate_model_record(
            valid_model_record
        )


def test_noncontiguous_tensor_rejected(
    valid_model_record,
):

    image = torch.zeros(
        (3, 32, 32),
        dtype=torch.float32,
    ).transpose(1, 2)

    assert not image.is_contiguous()

    valid_model_record["image"] = image

    with pytest.raises(
        ValueError,
        match="contiguous",
    ):

        validate_model_record(
            valid_model_record
        )


# ==================================================
# Real-data integration
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_real_model_dataset_alignment(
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

    dataset = ModelReadyCIFAR10Dataset(split)

    expected_records = get_split_records(
        manifest_records,
        split,
    )

    reference_transform = build_transform(split)

    assert len(dataset) == len(expected_records)

    for index in (
        0,
        len(dataset) // 2,
        len(dataset) - 1,
    ):

        raw_record = dataset._raw_dataset[index]

        original_image = (
            raw_record["image_rgb"].copy()
        )

        torch.random.default_generator.manual_seed(42)

        actual = dataset[index]

        validate_model_record(actual)

        assert actual["source_id"] == (
            expected_records[index]["source_id"]
        )

        assert actual["label"] == (
            expected_records[index]["label"]
        )

        for field in METADATA_FIELDS:

            assert actual[field] == raw_record[field]

        torch.random.default_generator.manual_seed(42)

        expected_tensor = transform_image(
            original_image,
            reference_transform,
        )

        torch.testing.assert_close(
            actual["image"],
            expected_tensor,
            rtol=0,
            atol=1e-6,
        )

        actual["image"].zero_()

        recovered = dataset._raw_dataset[index]

        np.testing.assert_array_equal(
            recovered["image_rgb"],
            original_image,
        )
