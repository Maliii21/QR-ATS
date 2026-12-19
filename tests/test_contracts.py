
"""Unit tests for QR-ATS shared data contracts."""

import random

import numpy as np
import pytest
import torch

from src.contracts import (
    ContractError,
    CORRUPTION_FAMILIES,
    CORRUPTION_TO_FAMILY,
    QUALITY_FEATURE_NAMES,
    validate_source_id,
    validate_split,
    validate_label,
    validate_corruption,
    validate_image,
    validate_logits,
    validate_quality_features,
    validate_dataset_record,
    validate_logit_record,
    validate_quality_record,
    example_key,
    logit_key,
    ensure_unique_keys,
    align_caches,
)

from src.seed import (
    SPLIT_SEED,
    MODEL_SEEDS,
    seed_everything,
    make_generator,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def metadata():
    """Create valid synthetic example metadata."""

    return {
        "source_id": "train:01234",
        "split": "calibrator_fit",
        "label": 3,
        "corruption_type": "gaussian_noise",
        "family": "noise",
        "severity": 2,
    }


@pytest.fixture
def image_record(metadata):
    return {
        **metadata,
        "image_rgb": np.zeros(
            (32, 32, 3),
            dtype=np.uint8,
        ),
    }


@pytest.fixture
def logit_record(metadata):
    return {
        **metadata,
        "model_seed": 42,
        "logits": np.arange(
            10,
            dtype=np.float32,
        ),
    }


@pytest.fixture
def quality_record(metadata):
    return {
        **metadata,
        "quality_features": np.arange(
            6,
            dtype=np.float32,
        ),
    }


# ==================================================
# Shared constants
# ==================================================

def test_corruption_registry():
    assert len(CORRUPTION_TO_FAMILY) == 16

    assert set(CORRUPTION_FAMILIES) == {
        "clean",
        "noise",
        "blur",
        "weather",
        "digital",
    }

    assert len(CORRUPTION_FAMILIES["noise"]) == 3
    assert len(CORRUPTION_FAMILIES["blur"]) == 4
    assert len(CORRUPTION_FAMILIES["weather"]) == 4
    assert len(CORRUPTION_FAMILIES["digital"]) == 4


def test_quality_feature_order():
    assert QUALITY_FEATURE_NAMES == (
        "brightness",
        "contrast",
        "sharpness",
        "noise",
        "clipping",
        "blockiness",
    )


# ==================================================
# Source ID validation
# ==================================================

@pytest.mark.parametrize(
    "source_id",
    [
        "train:00000",
        "train:49999",
        "test:00000",
        "test:09999",
    ],
)
def test_valid_source_ids(source_id):
    validate_source_id(source_id)


@pytest.mark.parametrize(
    "source_id",
    [
        "train:50000",
        "test:10000",
        "train:123",
        "validation:00001",
        "train:-0001",
        "",
        None,
        123,
    ],
)
def test_invalid_source_ids(source_id):
    with pytest.raises(ContractError):
        validate_source_id(source_id)


# ==================================================
# Split validation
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
def test_valid_training_splits(split):
    validate_split("train:00001", split)


def test_valid_test_split():
    validate_split("test:00001", "test")


@pytest.mark.parametrize(
    "source_id, split",
    [
        ("train:00001", "test"),
        ("test:00001", "classifier_train"),
        ("test:00001", "classifier_val"),
        ("test:00001", "calibrator_fit"),
        ("test:00001", "calibrator_dev"),
        ("train:00001", "unknown"),
    ],
)
def test_invalid_split_assignment(source_id, split):
    with pytest.raises(ContractError):
        validate_split(source_id, split)


# ==================================================
# Label validation
# ==================================================

@pytest.mark.parametrize(
    "label",
    [0, 3, 9, np.int64(5)],
)
def test_valid_labels(label):
    validate_label(label)


@pytest.mark.parametrize(
    "label",
    [-1, 10, 3.5, "3", True, None],
)
def test_invalid_labels(label):
    with pytest.raises(ContractError):
        validate_label(label)


# ==================================================
# Corruption validation
# ==================================================

def test_clean_corruption():
    validate_corruption("clean", "clean", 0)


@pytest.mark.parametrize(
    "corruption_type, family",
    [
        (corruption, family)
        for corruption, family
        in CORRUPTION_TO_FAMILY.items()
        if corruption != "clean"
    ],
)
@pytest.mark.parametrize("severity", [1, 2, 3, 4, 5])
def test_valid_corruptions(
    corruption_type,
    family,
    severity,
):
    validate_corruption(
        corruption_type,
        family,
        severity,
    )


@pytest.mark.parametrize(
    "corruption_type, family, severity",
    [
        ("clean", "clean", 1),
        ("clean", "noise", 0),
        ("gaussian_noise", "noise", 0),
        ("gaussian_noise", "noise", 6),
        ("gaussian_noise", "blur", 2),
        ("motion_blur", "blur", -1),
        ("unknown", "noise", 2),
        ("fog", "weather", 2.5),
        ("fog", "weather", True),
    ],
)
def test_invalid_corruptions(
    corruption_type,
    family,
    severity,
):
    with pytest.raises(ContractError):
        validate_corruption(
            corruption_type,
            family,
            severity,
        )


# ==================================================
# Image validation
# ==================================================

def test_valid_image():
    image = np.zeros(
        (32, 32, 3),
        dtype=np.uint8,
    )

    validate_image(image)


@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),
        (3, 32, 32),
        (64, 64, 3),
        (32, 32, 1),
    ],
)
def test_invalid_image_shape(shape):
    image = np.zeros(shape, dtype=np.uint8)

    with pytest.raises(ContractError):
        validate_image(image)


def test_invalid_image_dtype():
    image = np.zeros(
        (32, 32, 3),
        dtype=np.float32,
    )

    with pytest.raises(ContractError):
        validate_image(image)


def test_invalid_image_type():
    with pytest.raises(ContractError):
        validate_image([0, 1, 2])


# ==================================================
# Logit validation
# ==================================================

def test_valid_logits():
    validate_logits(
        np.zeros(10, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "shape",
    [(9,), (11,), (1, 10), (10, 1)],
)
def test_invalid_logit_shape(shape):
    with pytest.raises(ContractError):
        validate_logits(
            np.zeros(shape, dtype=np.float32)
        )


def test_invalid_logit_dtype():
    with pytest.raises(ContractError):
        validate_logits(
            np.zeros(10, dtype=np.float64)
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_logits(invalid_value):
    logits = np.zeros(10, dtype=np.float32)
    logits[0] = invalid_value

    with pytest.raises(ContractError):
        validate_logits(logits)


# ==================================================
# Quality feature validation
# ==================================================

def test_valid_quality_features():
    validate_quality_features(
        np.zeros(6, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "shape",
    [(5,), (7,), (1, 6)],
)
def test_invalid_quality_shape(shape):
    with pytest.raises(ContractError):
        validate_quality_features(
            np.zeros(shape, dtype=np.float32)
        )


def test_invalid_quality_dtype():
    with pytest.raises(ContractError):
        validate_quality_features(
            np.zeros(6, dtype=np.float64)
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_quality_features(invalid_value):
    quality = np.zeros(6, dtype=np.float32)
    quality[0] = invalid_value

    with pytest.raises(ContractError):
        validate_quality_features(quality)


# ==================================================
# Record validation
# ==================================================

def test_valid_dataset_record(image_record):
    validate_dataset_record(image_record)


def test_valid_logit_record(logit_record):
    validate_logit_record(logit_record)


def test_valid_quality_record(quality_record):
    validate_quality_record(quality_record)


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "split",
        "label",
        "corruption_type",
        "family",
        "severity",
        "image_rgb",
    ],
)
def test_missing_dataset_field(image_record, field):
    invalid = image_record.copy()
    invalid.pop(field)

    with pytest.raises(ContractError):
        validate_dataset_record(invalid)


@pytest.mark.parametrize(
    "seed",
    [0, 99, -1, "42", True],
)
def test_invalid_model_seed(logit_record, seed):
    invalid = {
        **logit_record,
        "model_seed": seed,
    }

    with pytest.raises(ContractError):
        validate_logit_record(invalid)


# ==================================================
# Unique keys
# ==================================================

def test_example_key(image_record):
    assert example_key(image_record) == (
        "train:01234",
        "gaussian_noise",
        2,
    )


def test_logit_key(logit_record):
    assert logit_key(logit_record) == (
        "train:01234",
        "gaussian_noise",
        2,
        42,
    )


def test_unique_example_keys(image_record):
    second = {
        **image_record,
        "severity": 3,
    }

    ensure_unique_keys([image_record, second])


def test_duplicate_example_keys(image_record):
    with pytest.raises(ContractError):
        ensure_unique_keys([
            image_record,
            image_record.copy(),
        ])


def test_different_model_seeds(logit_record):
    second = {
        **logit_record,
        "model_seed": 123,
    }

    ensure_unique_keys(
        [logit_record, second],
        key_fn=logit_key,
    )


# ==================================================
# Cache alignment
# ==================================================

def test_valid_cache_alignment(
    logit_record,
    quality_record,
):
    aligned = align_caches(
        [logit_record],
        [quality_record],
        model_seed=42,
    )

    assert len(aligned) == 1

    np.testing.assert_array_equal(
        aligned[0]["logits"],
        logit_record["logits"],
    )

    np.testing.assert_array_equal(
        aligned[0]["quality_features"],
        quality_record["quality_features"],
    )


def test_alignment_independent_of_row_order(
    logit_record,
    quality_record,
):
    second_logit = {
        **logit_record,
        "source_id": "train:01235",
        "logits": np.full(
            10, 2.0, dtype=np.float32
        ),
    }

    second_quality = {
        **quality_record,
        "source_id": "train:01235",
        "quality_features": np.full(
            6, 5.0, dtype=np.float32
        ),
    }

    aligned = align_caches(
        [logit_record, second_logit],
        [second_quality, quality_record],
        model_seed=42,
    )

    assert len(aligned) == 2

    by_id = {
        row["source_id"]: row
        for row in aligned
    }

    np.testing.assert_array_equal(
        by_id["train:01234"]["quality_features"],
        quality_record["quality_features"],
    )

    np.testing.assert_array_equal(
        by_id["train:01235"]["quality_features"],
        second_quality["quality_features"],
    )


def test_missing_quality_record(
    logit_record,
    quality_record,
):
    second_logit = {
        **logit_record,
        "source_id": "train:01235",
    }

    with pytest.raises(ContractError):
        align_caches(
            [logit_record, second_logit],
            [quality_record],
            model_seed=42,
        )


def test_extra_quality_record(
    logit_record,
    quality_record,
):
    second_quality = {
        **quality_record,
        "source_id": "train:01235",
    }

    with pytest.raises(ContractError):
        align_caches(
            [logit_record],
            [quality_record, second_quality],
            model_seed=42,
        )


def test_duplicate_logit_records(
    logit_record,
    quality_record,
):
    with pytest.raises(ContractError):
        align_caches(
            [logit_record, logit_record.copy()],
            [quality_record],
            model_seed=42,
        )


def test_duplicate_quality_records(
    logit_record,
    quality_record,
):
    with pytest.raises(ContractError):
        align_caches(
            [logit_record],
            [quality_record, quality_record.copy()],
            model_seed=42,
        )


def test_label_mismatch(
    logit_record,
    quality_record,
):
    invalid_quality = {
        **quality_record,
        "label": 8,
    }

    with pytest.raises(ContractError):
        align_caches(
            [logit_record],
            [invalid_quality],
            model_seed=42,
        )


def test_split_mismatch(
    logit_record,
    quality_record,
):
    invalid_quality = {
        **quality_record,
        "split": "calibrator_dev",
    }

    with pytest.raises(ContractError):
        align_caches(
            [logit_record],
            [invalid_quality],
            model_seed=42,
        )


def test_wrong_model_seed(
    logit_record,
    quality_record,
):
    with pytest.raises(ContractError):
        align_caches(
            [logit_record],
            [quality_record],
            model_seed=123,
        )


def test_empty_caches():
    with pytest.raises(ContractError):
        align_caches([], [], model_seed=42)


# ==================================================
# Reproducibility
# ==================================================

def test_registered_seeds():
    assert SPLIT_SEED == 2026
    assert MODEL_SEEDS == (42, 123, 2026)


def test_python_seed_reproducibility():
    seed_everything(42)
    first = random.random()

    seed_everything(42)
    second = random.random()

    assert first == second


def test_numpy_seed_reproducibility():
    seed_everything(42)
    first = np.random.rand(10)

    seed_everything(42)
    second = np.random.rand(10)

    np.testing.assert_array_equal(first, second)


def test_torch_seed_reproducibility():
    seed_everything(42)
    first = torch.rand(10)

    seed_everything(42)
    second = torch.rand(10)

    assert torch.equal(first, second)


def test_different_seeds():
    seed_everything(42)
    first = torch.rand(10)

    seed_everything(123)
    second = torch.rand(10)

    assert not torch.equal(first, second)


def test_independent_generators():
    first = make_generator(42)
    second = make_generator(42)

    assert torch.equal(
        torch.rand(10, generator=first),
        torch.rand(10, generator=second),
    )


@pytest.mark.parametrize(
    "seed",
    [-1, 2**32, "42", True, 3.5],
)
def test_invalid_random_seed(seed):
    with pytest.raises((TypeError, ValueError)):
        seed_everything(seed)


# ==================================================
# Cross-file consistency
# ==================================================

def test_configuration_consistency():
    import json
    from pathlib import Path

    import yaml

    from src.contracts import (
        NUM_CLASSES,
        IMAGE_SHAPE,
        LOGIT_DIM,
        QUALITY_DIM,
        SPLIT_COUNTS,
        MODEL_SEEDS as CONTRACT_MODEL_SEEDS,
    )

    root = Path(__file__).resolve().parents[1]

    with (root / "configs/backbone.yaml").open(
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    with (root / "manifests/class_map.json").open(
        encoding="utf-8"
    ) as file:
        class_map = json.load(file)

    assert config["splits"]["seed"] == SPLIT_SEED

    assert tuple(
        config["training"]["seeds"]
    ) == MODEL_SEEDS

    assert CONTRACT_MODEL_SEEDS == MODEL_SEEDS

    for split, expected_count in SPLIT_COUNTS.items():
        assert config["splits"][split] == expected_count

    assert sum(
        count
        for split, count in SPLIT_COUNTS.items()
        if split != "test"
    ) == 50000

    assert SPLIT_COUNTS["test"] == 10000

    assert config["dataset"]["num_classes"] == NUM_CLASSES
    assert config["model"]["num_classes"] == NUM_CLASSES

    assert len(class_map) == NUM_CLASSES

    expected_classes = (
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    )

    assert set(class_map) == {
        str(i) for i in range(NUM_CLASSES)
    }

    assert tuple(
        class_map[str(i)]
        for i in range(NUM_CLASSES)
    ) == expected_classes

    image_size = config["dataset"]["image_size"]
    channels = config["dataset"]["channels"]

    assert IMAGE_SHAPE == (
        image_size,
        image_size,
        channels,
    )

    assert LOGIT_DIM == NUM_CLASSES
    assert QUALITY_DIM == 6
