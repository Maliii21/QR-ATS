
"""Tests for QR-ATS image preprocessing."""

import numpy as np
import pytest
import torch
import yaml

from src.data import (
    DEFAULT_BACKBONE_CONFIG_PATH,
    load_preprocessing_config,
    load_normalization,
    build_transform,
    transform_image,
    validate_model_input,
)

from src.contracts import (
    ContractError,
    IMAGE_SHAPE,
)


EVALUATION_SPLITS = (
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

TRAIN_SPLITS = (
    "classifier_train",
    *EVALUATION_SPLITS,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def rgb_image():

    rng = np.random.default_rng(2026)

    return rng.integers(
        0,
        256,
        size=IMAGE_SHAPE,
        dtype=np.uint8,
    )


@pytest.fixture
def evaluation_transform():

    return build_transform("classifier_val")


@pytest.fixture
def training_transform():

    return build_transform("classifier_train")


@pytest.fixture
def config_copy(tmp_path):

    path = tmp_path / "backbone.yaml"

    path.write_bytes(
        DEFAULT_BACKBONE_CONFIG_PATH.read_bytes()
    )

    return path


@pytest.fixture
def isolated_torch_rng():
    """Restore the RNG state after augmentation tests."""

    with torch.random.fork_rng(devices=[]):

        yield


# ==================================================
# Preprocessing configuration
# ==================================================

def test_default_preprocessing_configuration():

    config = load_preprocessing_config()

    assert config["normalization"] == "train_only"

    assert config["augmentation_scope"] == (
        "classifier_train"
    )

    assert config["random_crop"] == {
        "enabled": True,
        "size": 32,
        "padding": 4,
    }

    assert config["horizontal_flip"] == {
        "enabled": True,
        "probability": 0.5,
    }


@pytest.mark.parametrize(
    "field_path,invalid_value",
    [
        (
            ("preprocessing", "normalization"),
            "all_data",
        ),
        (
            ("preprocessing", "augmentation_scope"),
            "all_splits",
        ),
        (
            ("dataset", "image_size"),
            64,
        ),
        (
            ("dataset", "channels"),
            1,
        ),
        (
            ("preprocessing", "random_crop", "enabled"),
            "yes",
        ),
        (
            ("preprocessing", "horizontal_flip", "enabled"),
            1,
        ),
        (
            ("preprocessing", "random_crop", "size"),
            28,
        ),
        (
            ("preprocessing", "random_crop", "padding"),
            -1,
        ),
        (
            ("preprocessing", "random_crop", "padding"),
            1.5,
        ),
        (
            ("preprocessing", "random_crop", "padding"),
            True,
        ),
        (
            ("preprocessing", "horizontal_flip", "probability"),
            -0.1,
        ),
        (
            ("preprocessing", "horizontal_flip", "probability"),
            1.1,
        ),
        (
            ("preprocessing", "horizontal_flip", "probability"),
            True,
        ),
        (
            ("preprocessing", "horizontal_flip", "probability"),
            "0.5",
        ),
    ],
)
def test_invalid_preprocessing_configuration(
    config_copy,
    field_path,
    invalid_value,
):

    config = yaml.safe_load(
        config_copy.read_text(encoding="utf-8")
    )

    target = config

    for field in field_path[:-1]:

        target = target[field]

    target[field_path[-1]] = invalid_value

    config_copy.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_preprocessing_config(config_copy)


# ==================================================
# Transform construction
# ==================================================

def test_training_pipeline_operations(
    training_transform,
):

    names = [
        type(operation).__name__
        for operation in training_transform.transforms
    ]

    assert names == [
        "ToPILImage",
        "RandomCrop",
        "RandomHorizontalFlip",
        "ToTensor",
        "Normalize",
    ]


@pytest.mark.parametrize(
    "split",
    EVALUATION_SPLITS,
)
def test_evaluation_pipeline_operations(split):

    pipeline = build_transform(split)

    names = [
        type(operation).__name__
        for operation in pipeline.transforms
    ]

    assert names == [
        "ToPILImage",
        "ToTensor",
        "Normalize",
    ]


def test_training_augmentation_parameters(
    training_transform,
):

    crop = training_transform.transforms[1]

    flip = training_transform.transforms[2]

    assert tuple(crop.size) == (32, 32)

    assert crop.padding == 4

    assert crop.fill == 0

    assert crop.padding_mode == "constant"

    assert flip.p == 0.5


@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_normalization_parameters(split):

    pipeline = build_transform(split)

    normalization = pipeline.transforms[-1]

    mean, std = load_normalization()

    np.testing.assert_array_equal(
        normalization.mean,
        mean,
    )

    np.testing.assert_array_equal(
        normalization.std,
        std,
    )


def test_disabled_augmentations(config_copy):

    config = yaml.safe_load(
        config_copy.read_text(encoding="utf-8")
    )

    config["preprocessing"]["random_crop"][
        "enabled"
    ] = False

    config["preprocessing"]["horizontal_flip"][
        "enabled"
    ] = False

    config_copy.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    pipeline = build_transform(
        "classifier_train",
        config_path=config_copy,
    )

    names = [
        type(operation).__name__
        for operation in pipeline.transforms
    ]

    assert names == [
        "ToPILImage",
        "ToTensor",
        "Normalize",
    ]


@pytest.mark.parametrize(
    "split,error",
    [
        ("test", PermissionError),
        ("unknown_split", ValueError),
    ],
)
def test_unauthorized_transform_split(
    split,
    error,
):

    with pytest.raises(error):

        build_transform(split)


# ==================================================
# Tensor conversion and numerical correctness
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_output_tensor_contract(
    rgb_image,
    split,
):

    pipeline = build_transform(split)

    tensor = transform_image(
        rgb_image,
        pipeline,
    )

    validate_model_input(tensor)

    assert tensor.shape == (3, 32, 32)

    assert tensor.dtype == torch.float32

    assert tensor.is_contiguous()

    assert torch.isfinite(tensor).all()


@pytest.mark.parametrize(
    "rgb_values",
    [
        (0, 0, 0),
        (255, 255, 255),
        (64, 128, 192),
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
    ],
)
def test_known_rgb_normalization(
    evaluation_transform,
    rgb_values,
):

    image = np.empty(
        IMAGE_SHAPE,
        dtype=np.uint8,
    )

    image[:] = rgb_values

    actual = transform_image(
        image,
        evaluation_transform,
    )

    mean, std = load_normalization()

    expected = (
        torch.tensor(
            rgb_values,
            dtype=torch.float32,
        ) / 255.0
        - torch.tensor(
            mean,
            dtype=torch.float32,
        )
    ) / torch.tensor(
        std,
        dtype=torch.float32,
    )

    expected = expected[:, None, None].expand(
        3, 32, 32
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=1e-6,
    )


def test_matches_manual_preprocessing(
    rgb_image,
    evaluation_transform,
):

    mean, std = load_normalization()

    expected = (
        torch.from_numpy(rgb_image.copy())
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    expected = (
        expected
        - torch.tensor(
            mean,
            dtype=torch.float32,
        )[:, None, None]
    ) / torch.tensor(
        std,
        dtype=torch.float32,
    )[:, None, None]

    actual = transform_image(
        rgb_image,
        evaluation_transform,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=1e-6,
    )


# ==================================================
# Determinism and augmentation
# ==================================================

@pytest.mark.parametrize(
    "split",
    EVALUATION_SPLITS,
)
def test_evaluation_is_deterministic(
    rgb_image,
    split,
):

    pipeline = build_transform(split)

    first = transform_image(
        rgb_image,
        pipeline,
    )

    second = transform_image(
        rgb_image,
        pipeline,
    )

    assert torch.equal(first, second)


def test_evaluation_consistency_across_splits(
    rgb_image,
):

    outputs = [
        transform_image(
            rgb_image,
            build_transform(split),
        )
        for split in EVALUATION_SPLITS
    ]

    assert torch.equal(
        outputs[0],
        outputs[1],
    )

    assert torch.equal(
        outputs[0],
        outputs[2],
    )


def test_evaluation_does_not_consume_torch_rng(
    rgb_image,
    evaluation_transform,
):

    before = torch.random.get_rng_state().clone()

    transform_image(
        rgb_image,
        evaluation_transform,
    )

    after = torch.random.get_rng_state()

    assert torch.equal(before, after)


def test_training_same_seed_reproducibility(
    rgb_image,
    training_transform,
    isolated_torch_rng,
):

    torch.manual_seed(42)

    first = transform_image(
        rgb_image,
        training_transform,
    )

    torch.manual_seed(42)

    second = transform_image(
        rgb_image,
        training_transform,
    )

    assert torch.equal(first, second)


def test_training_augmentation_varies(
    rgb_image,
    training_transform,
    isolated_torch_rng,
):

    outputs = []

    for seed in (42, 123, 2026, 7, 11):

        torch.manual_seed(seed)

        outputs.append(
            transform_image(
                rgb_image,
                training_transform,
            )
        )

    assert any(
        not torch.equal(outputs[0], output)
        for output in outputs[1:]
    )


def test_forced_horizontal_flip(
    rgb_image,
    config_copy,
):

    config = yaml.safe_load(
        config_copy.read_text(encoding="utf-8")
    )

    config["preprocessing"]["random_crop"][
        "enabled"
    ] = False

    config["preprocessing"]["horizontal_flip"][
        "probability"
    ] = 1.0

    config_copy.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )

    actual = transform_image(
        rgb_image,
        build_transform(
            "classifier_train",
            config_path=config_copy,
        ),
    )

    expected = transform_image(
        rgb_image[:, ::-1, :].copy(),
        build_transform("classifier_val"),
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=1e-6,
    )


# ==================================================
# Raw image protection
# ==================================================

@pytest.mark.parametrize(
    "split",
    TRAIN_SPLITS,
)
def test_original_image_is_unchanged(
    rgb_image,
    split,
):

    original = rgb_image.copy()

    transform_image(
        rgb_image,
        build_transform(split),
    )

    np.testing.assert_array_equal(
        rgb_image,
        original,
    )


def test_tensor_modification_does_not_change_image(
    rgb_image,
    evaluation_transform,
):

    original = rgb_image.copy()

    tensor = transform_image(
        rgb_image,
        evaluation_transform,
    )

    tensor.zero_()

    np.testing.assert_array_equal(
        rgb_image,
        original,
    )


# ==================================================
# Invalid raw image rejection
# ==================================================

@pytest.mark.parametrize(
    "invalid_image",
    [
        None,
        [],
        np.zeros((32, 32), dtype=np.uint8),
        np.zeros((32, 32, 1), dtype=np.uint8),
        np.zeros((3, 32, 32), dtype=np.uint8),
        np.zeros((64, 64, 3), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.float32),
    ],
)
def test_invalid_raw_image_rejected(
    evaluation_transform,
    invalid_image,
):

    with pytest.raises(ContractError):

        transform_image(
            invalid_image,
            evaluation_transform,
        )


# ==================================================
# Invalid model tensor rejection
# ==================================================

@pytest.mark.parametrize(
    "invalid_tensor,expected_error",
    [
        (
            np.zeros((3, 32, 32), dtype=np.float32),
            TypeError,
        ),
        (
            None,
            TypeError,
        ),
        (
            torch.zeros((32, 32, 3)),
            ValueError,
        ),
        (
            torch.zeros((1, 3, 32, 32)),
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
            torch.zeros(
                (3, 32, 32),
                dtype=torch.uint8,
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
def test_invalid_model_input_rejected(
    invalid_tensor,
    expected_error,
):

    with pytest.raises(expected_error):

        validate_model_input(invalid_tensor)
