
"""Tests for reproducible CIFAR-10 DataLoaders."""

import math

import pytest
import torch
import yaml

from torch.utils.data import (
    Dataset,
    RandomSampler,
    SequentialSampler,
)

import src.data as data_module

from src.contracts import (
    ContractError,
    SPLIT_COUNTS,
)

from src.data import (
    DATA_ROOT,
    DEFAULT_BACKBONE_CONFIG_PATH,
    MODEL_RECORD_FIELDS,
    build_dataloader,
    load_dataloader_config,
    load_split_manifest,
    get_split_records,
    validate_model_batch,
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

EXPECTED_LAST_BATCH = {
    "classifier_train": 64,
    "classifier_val": 8,
    "calibrator_fit": 32,
    "calibrator_dev": 104,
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
def mock_model_dataset(
    monkeypatch,
    manifest_records,
):
    """Provide synthetic model-ready records."""

    class SyntheticModelDataset(Dataset):

        def __init__(self, split, **kwargs):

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

            metadata = self.records[index]

            source_index = int(
                metadata["source_id"].split(":")[1]
            )

            image = torch.full(
                (3, 32, 32),
                source_index / 50000.0,
                dtype=torch.float32,
            )

            # Simulate training-only randomness.
            if self.split == "classifier_train":

                image = image + torch.rand(())

            return {
                **metadata,
                "corruption_type": "clean",
                "family": "clean",
                "severity": 0,
                "image": image,
            }

    monkeypatch.setattr(
        data_module,
        "ModelReadyCIFAR10Dataset",
        SyntheticModelDataset,
    )

    return SyntheticModelDataset


@pytest.fixture
def valid_batch():

    return {
        "source_id": [
            "train:00000",
            "train:00003",
        ],
        "split": [
            "classifier_train",
            "classifier_train",
        ],
        "label": torch.tensor(
            [6, 4],
            dtype=torch.int64,
        ),
        "corruption_type": ["clean", "clean"],
        "family": ["clean", "clean"],
        "severity": torch.zeros(
            2,
            dtype=torch.int64,
        ),
        "image": torch.zeros(
            (2, 3, 32, 32),
            dtype=torch.float32,
        ),
    }


@pytest.fixture
def config_copy(tmp_path):

    with DEFAULT_BACKBONE_CONFIG_PATH.open(
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    path = tmp_path / "backbone.yaml"

    return config, path


def write_config(config, path):

    path.write_text(
        yaml.safe_dump(config),
        encoding="utf-8",
    )


# ==================================================
# Configuration tests
# ==================================================

def test_default_dataloader_configuration():

    settings = load_dataloader_config()

    assert settings == {
        "train_batch_size": 128,
        "evaluation_batch_size": 128,
        "num_workers": 0,
        "model_seeds": (42, 123, 2026),
    }


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("training", "batch_size", 0),
        ("training", "batch_size", -1),
        ("training", "batch_size", True),
        ("training", "batch_size", 1.5),
        ("training", "batch_size", "128"),
        ("evaluation", "batch_size", 0),
        ("evaluation", "batch_size", -1),
        ("evaluation", "batch_size", False),
        ("evaluation", "batch_size", 2.5),
        ("runtime", "num_workers", -1),
        ("runtime", "num_workers", True),
        ("runtime", "num_workers", 1.5),
        ("runtime", "num_workers", "0"),
        ("training", "seeds", [42]),
        ("training", "seeds", [123, 42, 2026]),
        ("training", "seeds", [42, 123, 999]),
        ("training", "seeds", [42, 123, True]),
        ("training", "seeds", "42,123,2026"),
    ],
)
def test_invalid_dataloader_configuration(
    config_copy,
    section,
    field,
    value,
):

    config, path = config_copy

    config[section][field] = value

    write_config(config, path)

    with pytest.raises(ValueError):

        load_dataloader_config(path)


def test_custom_batch_sizes(
    config_copy,
    mock_model_dataset,
):

    config, path = config_copy

    config["training"]["batch_size"] = 64

    config["evaluation"]["batch_size"] = 32

    write_config(config, path)

    train_loader = build_dataloader(
        "classifier_train",
        seed=42,
        config_path=path,
    )

    evaluation_loader = build_dataloader(
        "classifier_val",
        seed=42,
        config_path=path,
    )

    assert train_loader.batch_size == 64

    assert evaluation_loader.batch_size == 32


# ==================================================
# Configuration tests
# ==================================================

def test_default_dataloader_configuration():

    settings = load_dataloader_config()

    assert settings == {
        "train_batch_size": 128,
        "evaluation_batch_size": 128,
        "num_workers": 0,
        "model_seeds": (42, 123, 2026),
    }


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("training", "batch_size", 0),
        ("training", "batch_size", -1),
        ("training", "batch_size", True),
        ("training", "batch_size", 1.5),
        ("training", "batch_size", "128"),
        ("evaluation", "batch_size", 0),
        ("evaluation", "batch_size", -1),
        ("evaluation", "batch_size", False),
        ("evaluation", "batch_size", 2.5),
        ("runtime", "num_workers", -1),
        ("runtime", "num_workers", True),
        ("runtime", "num_workers", 1.5),
        ("runtime", "num_workers", "0"),
        ("training", "seeds", [42]),
        ("training", "seeds", [123, 42, 2026]),
        ("training", "seeds", [42, 123, 999]),
        ("training", "seeds", [42, 123, True]),
        ("training", "seeds", "42,123,2026"),
    ],
)
def test_invalid_dataloader_configuration(
    config_copy,
    section,
    field,
    value,
):

    config, path = config_copy

    config[section][field] = value

    write_config(config, path)

    with pytest.raises(ValueError):

        load_dataloader_config(path)


def test_custom_batch_sizes(
    config_copy,
    mock_model_dataset,
):

    config, path = config_copy

    config["training"]["batch_size"] = 64

    config["evaluation"]["batch_size"] = 32

    write_config(config, path)

    train_loader = build_dataloader(
        "classifier_train",
        seed=42,
        config_path=path,
    )

    evaluation_loader = build_dataloader(
        "classifier_val",
        seed=42,
        config_path=path,
    )

    assert train_loader.batch_size == 64

    assert evaluation_loader.batch_size == 32


# ==================================================
# DataLoader construction
# ==================================================

@pytest.mark.parametrize("split", TRAIN_SPLITS)
def test_loader_configuration(
    mock_model_dataset,
    split,
):

    loader = build_dataloader(split, seed=42)

    assert len(loader.dataset) == SPLIT_COUNTS[split]

    assert len(loader) == math.ceil(
        SPLIT_COUNTS[split] / 128
    )

    assert loader.batch_size == 128

    assert loader.num_workers == 0

    assert loader.drop_last is False

    assert loader.pin_memory is False

    assert loader.persistent_workers is False

    assert loader.generator is not None

    assert loader.worker_init_fn is data_module.seed_worker


@pytest.mark.parametrize("split", TRAIN_SPLITS)
def test_sampler_type(
    mock_model_dataset,
    split,
):

    loader = build_dataloader(split, seed=42)

    expected = (
        RandomSampler
        if split == "classifier_train"
        else SequentialSampler
    )

    assert isinstance(loader.sampler, expected)


@pytest.mark.parametrize("split", TRAIN_SPLITS)
def test_first_batch_contract(
    mock_model_dataset,
    split,
):

    loader = build_dataloader(split, seed=42)

    batch = next(iter(loader))

    validate_model_batch(batch, split)

    assert set(batch) == MODEL_RECORD_FIELDS

    assert batch["image"].shape == (
        128, 3, 32, 32
    )

    assert batch["image"].dtype == torch.float32

    assert batch["label"].shape == (128,)

    assert batch["label"].dtype == torch.int64

    assert len(batch["source_id"]) == 128


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_registered_seeds(
    mock_model_dataset,
    seed,
):

    loader = build_dataloader(
        "classifier_train",
        seed=seed,
    )

    assert loader.generator.initial_seed() == seed


def test_independent_generators(
    mock_model_dataset,
):

    first = build_dataloader(
        "classifier_train",
        seed=42,
    )

    second = build_dataloader(
        "classifier_train",
        seed=42,
    )

    assert first.generator is not second.generator

    assert torch.equal(
        first.generator.get_state(),
        second.generator.get_state(),
    )


def test_pin_memory_configuration(
    mock_model_dataset,
):

    loader = build_dataloader(
        "classifier_val",
        seed=42,
        pin_memory=True,
    )

    assert loader.pin_memory is True


# ==================================================
# Access protection
# ==================================================

@pytest.mark.parametrize(
    "split,error",
    [
        ("test", PermissionError),
        ("unknown_split", ValueError),
    ],
)
def test_unauthorized_split(
    monkeypatch,
    split,
    error,
):

    def forbidden_call(*args, **kwargs):

        pytest.fail(
            "Unauthorized split reached dataset construction."
        )

    monkeypatch.setattr(
        data_module,
        "ModelReadyCIFAR10Dataset",
        forbidden_call,
    )

    with pytest.raises(error):

        build_dataloader(split, seed=42)


@pytest.mark.parametrize(
    "seed",
    [999, -1, 0, True, 42.0, "42", None],
)
def test_invalid_seed(
    monkeypatch,
    seed,
):

    def forbidden_call(*args, **kwargs):

        pytest.fail(
            "Invalid seed reached dataset construction."
        )

    monkeypatch.setattr(
        data_module,
        "ModelReadyCIFAR10Dataset",
        forbidden_call,
    )

    with pytest.raises(ValueError):

        build_dataloader(
            "classifier_train",
            seed=seed,
        )


@pytest.mark.parametrize(
    "value",
    [1, "True", None],
)
def test_invalid_pin_memory(value):

    with pytest.raises(TypeError):

        build_dataloader(
            "classifier_val",
            seed=42,
            pin_memory=value,
        )


# ==================================================
# Batch validation
# ==================================================

def test_valid_batch(valid_batch):

    validate_model_batch(
        valid_batch,
        "classifier_train",
    )


@pytest.mark.parametrize(
    "field",
    sorted(MODEL_RECORD_FIELDS),
)
def test_missing_batch_field(
    valid_batch,
    field,
):

    del valid_batch[field]

    with pytest.raises(ValueError):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


def test_unexpected_batch_field(valid_batch):

    valid_batch["unexpected"] = True

    with pytest.raises(ValueError):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


@pytest.mark.parametrize(
    "batch",
    [None, [], "batch"],
)
def test_invalid_batch_type(batch):

    with pytest.raises(TypeError):

        validate_model_batch(
            batch,
            "classifier_train",
        )


@pytest.mark.parametrize(
    "image,error",
    [
        (None, TypeError),
        (
            torch.zeros((3, 32, 32)),
            ValueError,
        ),
        (
            torch.zeros((2, 32, 32, 3)),
            ValueError,
        ),
        (
            torch.zeros((0, 3, 32, 32)),
            ValueError,
        ),
        (
            torch.zeros(
                (2, 3, 32, 32),
                dtype=torch.float64,
            ),
            ValueError,
        ),
        (
            torch.full(
                (2, 3, 32, 32),
                float("nan"),
            ),
            ValueError,
        ),
        (
            torch.full(
                (2, 3, 32, 32),
                float("inf"),
            ),
            ValueError,
        ),
        (
            torch.zeros(
                (2, 3, 32, 32)
            ).transpose(2, 3),
            ValueError,
        ),
    ],
)
def test_invalid_batch_images(
    valid_batch,
    image,
    error,
):

    valid_batch["image"] = image

    with pytest.raises(error):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


@pytest.mark.parametrize(
    "field",
    ["label", "severity"],
)
@pytest.mark.parametrize(
    "value,error",
    [
        ([0, 1], TypeError),
        (
            torch.zeros(2, dtype=torch.float32),
            ValueError,
        ),
        (
            torch.zeros(3, dtype=torch.int64),
            ValueError,
        ),
        (
            torch.zeros((2, 1), dtype=torch.int64),
            ValueError,
        ),
    ],
)
def test_invalid_numeric_metadata(
    valid_batch,
    field,
    value,
    error,
):

    valid_batch[field] = value

    with pytest.raises(error):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


@pytest.mark.parametrize(
    "field",
    [
        "source_id",
        "split",
        "family",
        "corruption_type",
    ],
)
@pytest.mark.parametrize(
    "value,error",
    [
        ("invalid", TypeError),
        (["single"], ValueError),
        ([1, 2], TypeError),
    ],
)
def test_invalid_string_metadata(
    valid_batch,
    field,
    value,
    error,
):

    valid_batch[field] = value

    with pytest.raises(error):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


@pytest.mark.parametrize("label", [-1, 10])
def test_invalid_label_value(
    valid_batch,
    label,
):

    valid_batch["label"][0] = label

    with pytest.raises(ContractError):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


def test_duplicate_source_id(valid_batch):

    valid_batch["source_id"][1] = (
        valid_batch["source_id"][0]
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


def test_wrong_split_in_batch(valid_batch):

    valid_batch["split"][0] = "calibrator_fit"

    with pytest.raises(
        ValueError,
        match="split",
    ):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


def test_corrupted_record_rejected(valid_batch):

    valid_batch["family"][0] = "noise"

    valid_batch["corruption_type"][0] = (
        "gaussian_noise"
    )

    valid_batch["severity"][0] = 1

    with pytest.raises(
        ValueError,
        match="clean",
    ):

        validate_model_batch(
            valid_batch,
            "classifier_train",
        )


def test_official_test_batch_blocked(valid_batch):

    with pytest.raises(PermissionError):

        validate_model_batch(
            valid_batch,
            "test",
        )


def test_unknown_batch_split(valid_batch):

    with pytest.raises(ValueError):

        validate_model_batch(
            valid_batch,
            "unknown_split",
        )


# ==================================================
# Reproducibility
# ==================================================

def capture_batches(seed, split, count=3):

    torch.random.default_generator.manual_seed(seed)

    loader = build_dataloader(
        split,
        seed=seed,
    )

    iterator = iter(loader)

    captured = []

    for _ in range(count):

        batch = next(iterator)

        captured.append({
            "source_id": tuple(batch["source_id"]),
            "image": batch["image"].clone(),
            "label": batch["label"].clone(),
        })

    return captured


def test_same_seed_reproducibility(
    mock_model_dataset,
):

    first = capture_batches(
        42,
        "classifier_train",
    )

    second = capture_batches(
        42,
        "classifier_train",
    )

    for a, b in zip(first, second):

        assert a["source_id"] == b["source_id"]

        assert torch.equal(
            a["image"],
            b["image"],
        )

        assert torch.equal(
            a["label"],
            b["label"],
        )


def test_different_seed_sampling(
    mock_model_dataset,
):

    first = capture_batches(
        42,
        "classifier_train",
    )

    second = capture_batches(
        123,
        "classifier_train",
    )

    assert any(
        a["source_id"] != b["source_id"]
        for a, b in zip(first, second)
    )


@pytest.mark.parametrize(
    "split",
    EVALUATION_SPLITS,
)
def test_evaluation_seed_independence(
    mock_model_dataset,
    split,
):

    first = capture_batches(42, split)

    second = capture_batches(123, split)

    for a, b in zip(first, second):

        assert a["source_id"] == b["source_id"]

        assert torch.equal(
            a["image"],
            b["image"],
        )

        assert torch.equal(
            a["label"],
            b["label"],
        )


def test_sampling_changes_between_epochs(
    mock_model_dataset,
):

    loader = build_dataloader(
        "classifier_train",
        seed=42,
    )

    first = list(loader.sampler)

    second = list(loader.sampler)

    assert first != second

    assert sorted(first) == sorted(second)


def test_sampling_sequence_reproducibility(
    mock_model_dataset,
):

    first = build_dataloader(
        "classifier_train",
        seed=42,
    )

    second = build_dataloader(
        "classifier_train",
        seed=42,
    )

    for _ in range(3):

        assert list(first.sampler) == list(
            second.sampler
        )


# ==================================================
# Full epoch coverage
# ==================================================

def verify_epoch(loader, expected_records, split):

    expected_labels = {
        record["source_id"]: record["label"]
        for record in expected_records
    }

    observed_ids = []

    seen_ids = set()

    batch_count = 0

    last_batch_size = None

    for batch in loader:

        validate_model_batch(batch, split)

        batch_count += 1

        ids = batch["source_id"]

        labels = batch["label"].tolist()

        last_batch_size = len(ids)

        for source_id, label in zip(ids, labels):

            assert source_id in expected_labels

            assert source_id not in seen_ids

            assert label == expected_labels[source_id]

            seen_ids.add(source_id)

            observed_ids.append(source_id)

    assert batch_count == len(loader)

    assert len(observed_ids) == len(expected_records)

    assert seen_ids == set(expected_labels)

    assert last_batch_size == (
        EXPECTED_LAST_BATCH[split]
    )

    if split != "classifier_train":

        assert observed_ids == [
            record["source_id"]
            for record in expected_records
        ]

    return seen_ids


@pytest.mark.parametrize("split", TRAIN_SPLITS)
def test_full_synthetic_epoch(
    mock_model_dataset,
    manifest_records,
    split,
):

    loader = build_dataloader(split, seed=42)

    expected_records = get_split_records(
        manifest_records,
        split,
    )

    verify_epoch(
        loader,
        expected_records,
        split,
    )


def test_sampler_full_coverage(
    mock_model_dataset,
):

    loader = build_dataloader(
        "classifier_train",
        seed=42,
    )

    indices = list(loader.sampler)

    assert len(indices) == 40000

    assert len(set(indices)) == 40000

    assert set(indices) == set(range(40000))


# ==================================================
# Real-data integration
# ==================================================

@pytest.fixture
def require_real_data():

    directory = DATA_ROOT / "cifar-10-batches-py"

    if not directory.is_dir():

        pytest.skip(
            "Local CIFAR-10 dataset is unavailable."
        )


@pytest.mark.parametrize("split", TRAIN_SPLITS)
def test_real_first_batch(
    require_real_data,
    manifest_records,
    split,
):

    loader = build_dataloader(split, seed=42)

    expected = {
        record["source_id"]: record["label"]
        for record in get_split_records(
            manifest_records,
            split,
        )
    }

    batch = next(iter(loader))

    validate_model_batch(batch, split)

    for source_id, label in zip(
        batch["source_id"],
        batch["label"].tolist(),
    ):

        assert source_id in expected

        assert label == expected[source_id]


def test_real_training_reproducibility(
    require_real_data,
):

    first = capture_batches(
        42,
        "classifier_train",
    )

    second = capture_batches(
        42,
        "classifier_train",
    )

    for a, b in zip(first, second):

        assert a["source_id"] == b["source_id"]

        assert torch.equal(
            a["image"],
            b["image"],
        )

        assert torch.equal(
            a["label"],
            b["label"],
        )


def test_real_calibrator_dev_full_epoch(
    require_real_data,
    manifest_records,
):

    loader = build_dataloader(
        "calibrator_dev",
        seed=42,
    )

    expected_records = get_split_records(
        manifest_records,
        "calibrator_dev",
    )

    verify_epoch(
        loader,
        expected_records,
        "calibrator_dev",
    )
