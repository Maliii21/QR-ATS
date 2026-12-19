
"""Tests for the shared synthetic fixture."""

from collections import Counter

import numpy as np
import pytest

from src.contracts import (
    align_caches,
    example_key,
)

from src.seed import MODEL_SEEDS
from src.synthetic_fixture import make_synthetic_fixture


@pytest.fixture(scope="module")
def synthetic_data():
    return make_synthetic_fixture()


def test_fixture_is_marked_synthetic(synthetic_data):
    assert synthetic_data["synthetic"] is True


def test_fixture_counts(synthetic_data):
    assert len(synthetic_data["images"]) == 320
    assert len(synthetic_data["logits"]) == 960
    assert len(synthetic_data["quality"]) == 320


def test_fixture_split_counts(synthetic_data):
    counts = Counter(
        record["split"]
        for record in synthetic_data["images"]
    )

    assert counts == {
        "calibrator_fit": 160,
        "calibrator_dev": 160,
    }


def test_fixture_source_disjointness(synthetic_data):
    fit_ids = {
        record["source_id"]
        for record in synthetic_data["images"]
        if record["split"] == "calibrator_fit"
    }

    dev_ids = {
        record["source_id"]
        for record in synthetic_data["images"]
        if record["split"] == "calibrator_dev"
    }

    assert len(fit_ids) == 10
    assert len(dev_ids) == 10
    assert fit_ids.isdisjoint(dev_ids)


@pytest.mark.parametrize(
    "split",
    ["calibrator_fit", "calibrator_dev"],
)
def test_fixture_class_coverage(synthetic_data, split):
    labels = Counter(
        record["label"]
        for record in synthetic_data["images"]
        if record["split"] == split
        and record["corruption_type"] == "clean"
    )

    assert labels == {
        label: 1 for label in range(10)
    }


def test_fixture_image_quality_keys(synthetic_data):
    image_keys = {
        example_key(record)
        for record in synthetic_data["images"]
    }

    quality_keys = {
        example_key(record)
        for record in synthetic_data["quality"]
    }

    assert image_keys == quality_keys


@pytest.mark.parametrize("model_seed", MODEL_SEEDS)
@pytest.mark.parametrize(
    "split",
    ["calibrator_fit", "calibrator_dev"],
)
def test_fixture_cache_alignment(
    synthetic_data,
    model_seed,
    split,
):
    logits = [
        record
        for record in synthetic_data["logits"]
        if record["model_seed"] == model_seed
        and record["split"] == split
    ]

    quality = [
        record
        for record in synthetic_data["quality"]
        if record["split"] == split
    ]

    aligned = align_caches(
        logits,
        reversed(quality),
        model_seed=model_seed,
    )

    assert len(aligned) == 160

    quality_by_key = {
        example_key(record): record
        for record in quality
    }

    for record in aligned:
        expected = quality_by_key[example_key(record)]

        np.testing.assert_array_equal(
            record["quality_features"],
            expected["quality_features"],
        )


def test_fixture_reproducibility():
    first = make_synthetic_fixture(seed=42)
    second = make_synthetic_fixture(seed=42)

    for group, field in (
        ("images", "image_rgb"),
        ("logits", "logits"),
        ("quality", "quality_features"),
    ):
        for a, b in zip(
            first[group],
            second[group],
            strict=True,
        ):
            assert example_key(a) == example_key(b)

            if group == "logits":
                assert a["model_seed"] == b["model_seed"]

            np.testing.assert_array_equal(
                a[field],
                b[field],
            )
