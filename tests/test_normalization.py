
"""Tests for training-only RGB normalization statistics."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.compute_normalization import (
    compute_channel_statistics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = PROJECT_ROOT / "manifests"


# ==================================================
# Shared synthetic fixtures
# ==================================================

@pytest.fixture
def random_images():
    rng = np.random.default_rng(2026)

    return rng.integers(
        0,
        256,
        size=(12, 32, 32, 3),
        dtype=np.uint8,
    )


# ==================================================
# Numerical correctness
# ==================================================

def test_known_black_white_statistics():

    images = np.zeros(
        (2, 32, 32, 3),
        dtype=np.uint8,
    )

    images[1] = 255

    indices = np.array([0, 1])

    mean, std, pixel_count = (
        compute_channel_statistics(
            images,
            indices,
        )
    )

    np.testing.assert_allclose(
        mean,
        [0.5, 0.5, 0.5],
        atol=1e-12,
    )

    np.testing.assert_allclose(
        std,
        [0.5, 0.5, 0.5],
        atol=1e-12,
    )

    assert pixel_count == 2048


def test_rgb_channel_order():

    images = np.zeros(
        (2, 32, 32, 3),
        dtype=np.uint8,
    )

    images[0] = [0, 64, 128]

    images[1] = [64, 128, 255]

    mean, std, _ = (
        compute_channel_statistics(
            images,
            np.array([0, 1]),
        )
    )

    expected_mean = np.array([
        32.0,
        96.0,
        191.5,
    ]) / 255.0

    expected_std = np.array([
        32.0,
        32.0,
        63.5,
    ]) / 255.0

    np.testing.assert_allclose(
        mean,
        expected_mean,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        std,
        expected_std,
        atol=1e-12,
    )


def test_matches_numpy_reference(random_images):

    indices = np.array([0, 2, 4, 6, 8])

    mean, std, count = (
        compute_channel_statistics(
            random_images,
            indices,
        )
    )

    selected = (
        random_images[indices]
        .astype(np.float64) / 255.0
    )

    expected_mean = selected.mean(
        axis=(0, 1, 2)
    )

    expected_std = selected.std(
        axis=(0, 1, 2),
        ddof=0,
    )

    np.testing.assert_allclose(
        mean,
        expected_mean,
        rtol=0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        std,
        expected_std,
        rtol=0,
        atol=1e-12,
    )

    assert count == len(indices) * 32 * 32


def test_output_dtype(random_images):

    mean, std, _ = (
        compute_channel_statistics(
            random_images,
            np.arange(len(random_images)),
        )
    )

    assert mean.dtype == np.float64

    assert std.dtype == np.float64

    assert mean.shape == (3,)

    assert std.shape == (3,)


# ==================================================
# Subset isolation
# ==================================================

def test_excluded_images_do_not_affect_statistics(
    random_images,
):

    indices = np.array([0, 1, 2, 3])

    mean_before, std_before, count_before = (
        compute_channel_statistics(
            random_images,
            indices,
        )
    )

    modified = random_images.copy()

    # Change only images outside the selected subset.
    modified[4:] = 255

    mean_after, std_after, count_after = (
        compute_channel_statistics(
            modified,
            indices,
        )
    )

    np.testing.assert_array_equal(
        mean_before,
        mean_after,
    )

    np.testing.assert_array_equal(
        std_before,
        std_after,
    )

    assert count_before == count_after


# ==================================================
# Chunk consistency
# ==================================================

@pytest.mark.parametrize(
    "chunk_size",
    [1, 2, 5, 12, 512],
)
def test_chunk_consistency(
    random_images,
    chunk_size,
):

    indices = np.arange(len(random_images))

    reference_mean, reference_std, reference_count = (
        compute_channel_statistics(
            random_images,
            indices,
            chunk_size=len(indices),
        )
    )

    mean, std, count = (
        compute_channel_statistics(
            random_images,
            indices,
            chunk_size=chunk_size,
        )
    )

    np.testing.assert_allclose(
        mean,
        reference_mean,
        rtol=0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        std,
        reference_std,
        rtol=0,
        atol=1e-12,
    )

    assert count == reference_count


# ==================================================
# Invalid input rejection
# ==================================================

@pytest.mark.parametrize(
    "invalid_case",
    [
        "wrong_image_shape",
        "wrong_image_dimensions",
        "wrong_image_dtype",
        "empty_indices",
        "wrong_index_shape",
        "float_indices",
        "negative_index",
        "out_of_range_index",
        "duplicate_indices",
        "zero_chunk_size",
        "negative_chunk_size",
        "constant_images",
    ],
)
def test_invalid_inputs(
    random_images,
    invalid_case,
):

    images = random_images.copy()

    indices = np.array([0, 1, 2])

    chunk_size = 512

    if invalid_case == "wrong_image_shape":
        images = images[:, :, :, :1]

    elif invalid_case == "wrong_image_dimensions":
        images = images[0]

    elif invalid_case == "wrong_image_dtype":
        images = images.astype(np.float32)

    elif invalid_case == "empty_indices":
        indices = np.array([], dtype=np.int64)

    elif invalid_case == "wrong_index_shape":
        indices = indices.reshape(-1, 1)

    elif invalid_case == "float_indices":
        indices = indices.astype(np.float32)

    elif invalid_case == "negative_index":
        indices[0] = -1

    elif invalid_case == "out_of_range_index":
        indices[0] = len(images)

    elif invalid_case == "duplicate_indices":
        indices = np.array([0, 0, 1])

    elif invalid_case == "zero_chunk_size":
        chunk_size = 0

    elif invalid_case == "negative_chunk_size":
        chunk_size = -1

    elif invalid_case == "constant_images":
        images[:] = 0

    with pytest.raises(ValueError):

        compute_channel_statistics(
            images,
            indices,
            chunk_size=chunk_size,
        )


# ==================================================
# Saved normalization metadata
# ==================================================

@pytest.fixture(scope="module")
def normalization_metadata():

    path = MANIFEST_DIR / "normalization.json"

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def test_normalization_source_split(
    normalization_metadata,
):

    assert (
        normalization_metadata["source_split"]
        == "classifier_train"
    )

    assert (
        normalization_metadata["num_images"]
        == 40000
    )

    assert (
        normalization_metadata["pixels_per_channel"]
        == 40960000
    )

    assert (
        normalization_metadata["augmentation_applied"]
        is False
    )


def test_normalization_channel_configuration(
    normalization_metadata,
):

    assert normalization_metadata["channel_order"] == [
        "R", "G", "B"
    ]

    assert normalization_metadata["input_range"] == [
        0.0, 1.0
    ]

    assert (
        normalization_metadata["standard_deviation"]
        == "population"
    )

    assert (
        normalization_metadata["model_input_dtype"]
        == "float32"
    )


def test_normalization_values(
    normalization_metadata,
):

    mean = np.asarray(
        normalization_metadata["mean"]
    )

    std = np.asarray(
        normalization_metadata["std"]
    )

    assert mean.shape == (3,)

    assert std.shape == (3,)

    assert np.all(np.isfinite(mean))

    assert np.all(np.isfinite(std))

    assert np.all((mean >= 0) & (mean <= 1))

    assert np.all((std > 0) & (std <= 0.5))


def test_normalization_manifest_checksum(
    normalization_metadata,
):

    manifest_path = (
        MANIFEST_DIR / "split_ids.csv"
    )

    split_metadata = json.loads(
        (MANIFEST_DIR / "split_metadata.json")
        .read_text(encoding="utf-8")
    )

    with manifest_path.open("rb") as file:

        actual_hash = hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()

    assert (
        normalization_metadata["split_manifest_sha256"]
        == split_metadata["manifest"]["sha256"]
        == actual_hash
    )
