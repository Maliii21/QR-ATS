
"""Tests for the QR-ATS training configuration."""

import copy

import pytest
import yaml

from src.contracts import SPLIT_COUNTS
from src.seed import MODEL_SEEDS

from src.training_config import (
    DEFAULT_BACKBONE_CONFIG_PATH,
    require_mapping,
    require_field,
    require_exact_integer,
    require_exact_number,
    require_exact_string,
    require_exact_boolean,
    validate_training_section,
    validate_split_section,
    validate_checkpoint_section,
    validate_pilot_section,
    validate_runtime_section,
    validate_evaluation_section,
    validate_outputs_section,
    load_training_config,
    resolve_run_config,
)


# ============================================================
# Fixtures and helpers
# ============================================================


@pytest.fixture
def valid_config():
    """Load a fresh copy of the canonical configuration."""

    with DEFAULT_BACKBONE_CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        return yaml.safe_load(file)


def write_config(tmp_path, config):
    """Write a temporary configuration for testing."""

    path = tmp_path / "backbone.yaml"

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False,
        )

    return path


def set_nested_value(mapping, path, value):
    """Replace a nested configuration value."""

    current = mapping

    for key in path[:-1]:

        current = current[key]

    current[path[-1]] = value


# ============================================================
# 1. Validation helper tests
# ============================================================


def test_require_mapping_valid():

    value = {"name": "QR-ATS"}

    assert require_mapping(
        value, "section"
    ) is value


@pytest.mark.parametrize(
    "value",
    [None, [], "invalid", 42],
)
def test_require_mapping_invalid(value):

    with pytest.raises(ValueError):

        require_mapping(value, "section")


def test_require_field_valid():

    assert require_field(
        {"epochs": 60},
        "epochs",
        "training",
    ) == 60


def test_require_field_missing():

    with pytest.raises(
        ValueError,
        match="training.epochs",
    ):

        require_field(
            {},
            "epochs",
            "training",
        )


def test_require_exact_integer_valid():

    assert require_exact_integer(
        60, 60, "epochs"
    ) == 60


@pytest.mark.parametrize(
    "value",
    [True, False, 60.0, "60", None, 59, 61],
)
def test_require_exact_integer_invalid(value):

    with pytest.raises(ValueError):

        require_exact_integer(
            value, 60, "epochs"
        )


@pytest.mark.parametrize(
    "value",
    [0, 0.0],
)
def test_require_exact_number_valid(value):

    result = require_exact_number(
        value, 0.0, "eta_min"
    )

    assert result == 0.0
    assert type(result) is float


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "0.1",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        0.2,
        10 ** 400,
    ],
)
def test_require_exact_number_invalid(value):

    with pytest.raises(ValueError):

        require_exact_number(
            value, 0.1, "learning_rate"
        )


def test_require_exact_string_valid():

    assert require_exact_string(
        "SGD", "SGD", "optimizer"
    ) == "SGD"


@pytest.mark.parametrize(
    "value",
    [None, 42, "Adam", "sgd"],
)
def test_require_exact_string_invalid(value):

    with pytest.raises(ValueError):

        require_exact_string(
            value, "SGD", "optimizer"
        )


def test_require_exact_boolean_valid():

    assert require_exact_boolean(
        True, True, "deterministic"
    ) is True


@pytest.mark.parametrize(
    "value",
    [False, 1, "true", None],
)
def test_require_exact_boolean_invalid(value):

    with pytest.raises(ValueError):

        require_exact_boolean(
            value, True, "deterministic"
        )


# ============================================================
# 2. Training hyperparameter tests
# ============================================================


def test_valid_training_section(valid_config):

    training = validate_training_section(
        valid_config["training"]
    )

    assert training == {
        "seeds": MODEL_SEEDS,
        "epochs": 60,
        "batch_size": 128,
        "loss": "cross_entropy",
        "optimizer": {
            "name": "SGD",
            "learning_rate": 0.1,
            "momentum": 0.9,
            "weight_decay": 0.0005,
        },
        "scheduler": {
            "name": "cosine_annealing",
            "t_max": 60,
            "eta_min": 0.0,
        },
    }


@pytest.mark.parametrize(
    "field",
    [
        "seeds",
        "epochs",
        "batch_size",
        "loss",
        "optimizer",
        "scheduler",
    ],
)
def test_missing_training_field(
    valid_config,
    field,
):

    training = valid_config["training"]

    del training[field]

    with pytest.raises(ValueError):

        validate_training_section(training)


@pytest.mark.parametrize(
    "path, value",
    [
        (("epochs",), 100),
        (("epochs",), 0),
        (("epochs",), 60.0),
        (("epochs",), True),
        (("batch_size",), 64),
        (("batch_size",), 0),
        (("batch_size",), True),
        (("loss",), "mse"),
        (("seeds",), [42]),
        (("seeds",), [42, 2026, 123]),
        (("seeds",), [42, 123, 999]),
        (("seeds",), [42.0, 123, 2026]),
        (("seeds",), [True, 123, 2026]),
        (("seeds",), None),
        (("optimizer",), None),
        (("optimizer", "name"), "Adam"),
        (("optimizer", "learning_rate"), 0.01),
        (("optimizer", "learning_rate"), -0.1),
        (("optimizer", "learning_rate"), float("nan")),
        (("optimizer", "learning_rate"), float("inf")),
        (("optimizer", "momentum"), 0.5),
        (("optimizer", "momentum"), True),
        (("optimizer", "weight_decay"), -0.01),
        (("optimizer", "weight_decay"), 0.0),
        (("scheduler",), None),
        (("scheduler", "name"), "step"),
        (("scheduler", "t_max"), 2),
        (("scheduler", "t_max"), 60.0),
        (("scheduler", "eta_min"), 0.01),
        (("scheduler", "eta_min"), float("nan")),
    ],
)
def test_invalid_training_hyperparameters(
    valid_config,
    path,
    value,
):

    training = valid_config["training"]

    set_nested_value(
        training,
        path,
        value,
    )

    with pytest.raises(ValueError):

        validate_training_section(training)


def test_training_validator_does_not_mutate_input(
    valid_config,
):

    training = valid_config["training"]

    original = copy.deepcopy(training)

    validate_training_section(training)

    assert training == original


def test_training_optimizer_result_is_independent(
    valid_config,
):

    training = valid_config["training"]

    result = validate_training_section(training)

    result["optimizer"]["learning_rate"] = 0.5

    assert training["optimizer"]["learning_rate"] == 0.1


def test_training_scheduler_result_is_independent(
    valid_config,
):

    training = valid_config["training"]

    result = validate_training_section(training)

    result["scheduler"]["t_max"] = 2

    assert training["scheduler"]["t_max"] == 60


# ============================================================
# 3. Split configuration tests
# ============================================================


def test_valid_split_section(valid_config):

    result = validate_split_section(
        valid_config["splits"]
    )

    assert result["seed"] == 2026
    assert result["stratified"] is True
    assert result["counts"] == SPLIT_COUNTS
    assert result["train_split"] == "classifier_train"
    assert result["validation_split"] == "classifier_val"


@pytest.mark.parametrize(
    "field, value",
    [
        ("seed", 42),
        ("stratified", False),
        ("classifier_train", 45000),
        ("classifier_val", 4000),
        ("calibrator_fit", 5000),
        ("calibrator_dev", 2000),
        ("test", 0),
    ],
)
def test_invalid_split_section(
    valid_config,
    field,
    value,
):

    splits = valid_config["splits"]

    splits[field] = value

    with pytest.raises(ValueError):

        validate_split_section(splits)


# ============================================================
# 4. Checkpoint configuration tests
# ============================================================


def test_valid_checkpoint_section(valid_config):

    result = validate_checkpoint_section(
        valid_config["checkpoint"]
    )

    assert result == {
        "selection_metric": "val_nll",
        "selection_mode": "min",
        "directory": "checkpoints",
        "freeze_after_training": True,
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("selection_metric", "val_accuracy"),
        ("selection_metric", "test_nll"),
        ("selection_mode", "max"),
        ("directory", ""),
        ("directory", "../checkpoints"),
        ("freeze_after_training", False),
    ],
)
def test_invalid_checkpoint_section(
    valid_config,
    field,
    value,
):

    checkpoint = valid_config["checkpoint"]

    checkpoint[field] = value

    with pytest.raises(ValueError):

        validate_checkpoint_section(checkpoint)


# ============================================================
# 5. Pilot configuration tests
# ============================================================


def test_valid_pilot_section(valid_config):

    assert validate_pilot_section(
        valid_config["pilot"]
    ) == {
        "seed": 42,
        "epochs": 2,
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("seed", 123),
        ("seed", True),
        ("epochs", 60),
        ("epochs", 0),
        ("epochs", 2.0),
    ],
)
def test_invalid_pilot_section(
    valid_config,
    field,
    value,
):

    pilot = valid_config["pilot"]

    pilot[field] = value

    with pytest.raises(ValueError):

        validate_pilot_section(pilot)


# ============================================================
# 6. Runtime configuration tests
# ============================================================


@pytest.mark.parametrize(
    "device",
    ["auto", "cuda"],
)
def test_valid_runtime_device(
    valid_config,
    device,
):

    runtime = valid_config["runtime"]

    runtime["device"] = device

    result = validate_runtime_section(runtime)

    assert result["device"] == device
    assert result["deterministic"] is True


@pytest.mark.parametrize(
    "workers",
    [0, 2, 4],
)
def test_valid_runtime_workers(
    valid_config,
    workers,
):

    runtime = valid_config["runtime"]

    runtime["num_workers"] = workers

    result = validate_runtime_section(runtime)

    assert result["num_workers"] == workers


@pytest.mark.parametrize(
    "field, value",
    [
        ("device", "cpu"),
        ("device", "mps"),
        ("device", None),
        ("num_workers", -1),
        ("num_workers", True),
        ("num_workers", 2.0),
        ("deterministic", False),
    ],
)
def test_invalid_runtime_section(
    valid_config,
    field,
    value,
):

    runtime = valid_config["runtime"]

    runtime[field] = value

    with pytest.raises(ValueError):

        validate_runtime_section(runtime)


# ============================================================
# 7. Evaluation configuration tests
# ============================================================


def test_valid_evaluation_section(valid_config):

    result = validate_evaluation_section(
        valid_config["evaluation"]
    )

    assert result == {
        "batch_size": 128,
        "protocol_lock_required_for_test": True,
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("batch_size", 64),
        ("batch_size", 0),
        ("batch_size", True),
        ("protocol_lock_required_for_test", False),
    ],
)
def test_invalid_evaluation_section(
    valid_config,
    field,
    value,
):

    evaluation = valid_config["evaluation"]

    evaluation[field] = value

    with pytest.raises(ValueError):

        validate_evaluation_section(evaluation)


# ============================================================
# 8. Output configuration tests
# ============================================================


def test_valid_outputs_section(valid_config):

    result = validate_outputs_section(
        valid_config["outputs"]
    )

    assert result == {
        "training_logs": "results/backbone_logs.csv",
        "logits_directory": "cache/logits",
    }


@pytest.mark.parametrize(
    "field, value",
    [
        ("training_logs", ""),
        ("training_logs", "../logs.csv"),
        ("logits_directory", ""),
        ("logits_directory", "../cache"),
        ("logits_directory", None),
    ],
)
def test_invalid_outputs_section(
    valid_config,
    field,
    value,
):

    outputs = valid_config["outputs"]

    outputs[field] = value

    with pytest.raises(ValueError):

        validate_outputs_section(outputs)


# ============================================================
# 9. Complete configuration loader tests
# ============================================================


def test_load_default_training_config():

    config = load_training_config()

    assert config["project"]["name"] == "QR-ATS"
    assert config["model"]["architecture"] == "resnet18"
    assert config["model"]["pretrained"] is False
    assert config["training"]["seeds"] == MODEL_SEEDS
    assert config["training"]["epochs"] == 60
    assert config["splits"]["counts"] == SPLIT_COUNTS


def test_load_custom_valid_config(
    tmp_path,
    valid_config,
):

    path = write_config(
        tmp_path,
        valid_config,
    )

    assert load_training_config(
        path
    ) == load_training_config()


@pytest.mark.parametrize(
    "section",
    [
        "project",
        "dataset",
        "model",
        "splits",
        "training",
        "checkpoint",
        "pilot",
        "runtime",
        "evaluation",
        "outputs",
    ],
)
def test_missing_configuration_section(
    tmp_path,
    valid_config,
    section,
):

    del valid_config[section]

    path = write_config(
        tmp_path,
        valid_config,
    )

    with pytest.raises(ValueError):

        load_training_config(path)


@pytest.mark.parametrize(
    "value",
    [None, [], "invalid", 42],
)
def test_invalid_configuration_root(
    tmp_path,
    value,
):

    path = write_config(
        tmp_path,
        value,
    )

    with pytest.raises(ValueError):

        load_training_config(path)


def test_invalid_project_name(
    tmp_path,
    valid_config,
):

    valid_config["project"]["name"] = "other-project"

    path = write_config(
        tmp_path,
        valid_config,
    )

    with pytest.raises(ValueError):

        load_training_config(path)


def test_missing_configuration_file(tmp_path):

    path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError):

        load_training_config(path)


def test_invalid_yaml_syntax(tmp_path):

    path = tmp_path / "invalid.yaml"

    path.write_text(
        "training: [1, 2",
        encoding="utf-8",
    )

    with pytest.raises(yaml.YAMLError):

        load_training_config(path)


@pytest.mark.parametrize(
    "field, value",
    [
        ("train_batch_size", 64),
        ("evaluation_batch_size", 64),
        ("num_workers", 99),
        ("model_seeds", (42,)),
    ],
)
def test_dataloader_configuration_mismatch(
    monkeypatch,
    field,
    value,
):

    import src.training_config as module

    original_loader = module.load_dataloader_config

    def modified_loader(config_path):

        result = original_loader(config_path)

        result[field] = value

        return result

    monkeypatch.setattr(
        module,
        "load_dataloader_config",
        modified_loader,
    )

    with pytest.raises(
        ValueError,
        match="mismatch",
    ):

        module.load_training_config()


def test_loading_configuration_does_not_modify_file(
    tmp_path,
    valid_config,
):

    path = write_config(
        tmp_path,
        valid_config,
    )

    original = path.read_bytes()

    load_training_config(path)

    assert path.read_bytes() == original


# ============================================================
# 10. Run configuration tests
# ============================================================


@pytest.mark.parametrize(
    "mode, seed, epochs",
    [
        ("pilot", 42, 2),
        ("full", 42, 60),
        ("full", 123, 60),
        ("full", 2026, 60),
    ],
)
def test_valid_run_configuration(
    mode,
    seed,
    epochs,
):

    run = resolve_run_config(
        mode=mode,
        seed=seed,
    )

    assert run["run_id"] == f"{mode}_seed_{seed}"
    assert run["mode"] == mode
    assert run["seed"] == seed
    assert run["epochs"] == epochs

    assert run["batch_size"] == 128
    assert run["loss"] == "cross_entropy"

    assert run["train_split"] == "classifier_train"
    assert run["validation_split"] == "classifier_val"

    assert run["requires_cuda"] is True
    assert run["research_eligible"] == (mode == "full")


@pytest.mark.parametrize(
    "mode, seed",
    [
        ("pilot", 123),
        ("pilot", 2026),
        ("full", 999),
        ("full", True),
        ("full", 42.0),
        ("full", "42"),
        ("invalid", 42),
        ("test", 42),
        ("", 42),
        (None, 42),
    ],
)
def test_invalid_run_configuration(
    mode,
    seed,
):

    with pytest.raises(ValueError):

        resolve_run_config(
            mode=mode,
            seed=seed,
        )


@pytest.mark.parametrize(
    "mode, seed",
    [
        ("pilot", 42),
        ("full", 42),
        ("full", 123),
        ("full", 2026),
    ],
)
def test_run_scheduler_configuration(
    mode,
    seed,
):

    run = resolve_run_config(
        mode=mode,
        seed=seed,
    )

    assert run["scheduler"] == {
        "name": "cosine_annealing",
        "t_max": 60,
        "eta_min": 0.0,
    }


def test_run_ids_are_unique():

    runs = [
        resolve_run_config("pilot", 42),
        resolve_run_config("full", 42),
        resolve_run_config("full", 123),
        resolve_run_config("full", 2026),
    ]

    run_ids = [
        run["run_id"]
        for run in runs
    ]

    assert len(run_ids) == 4
    assert len(set(run_ids)) == 4


def test_pilot_is_not_research_eligible():

    run = resolve_run_config("pilot", 42)

    assert run["research_eligible"] is False


def test_run_configurations_are_independent():

    first = resolve_run_config("full", 42)

    second = resolve_run_config("full", 42)

    first["optimizer"]["learning_rate"] = 0.5

    first["scheduler"]["t_max"] = 2

    assert second["optimizer"]["learning_rate"] == 0.1

    assert second["scheduler"]["t_max"] == 60


def test_run_checkpoint_selection_policy():

    run = resolve_run_config("full", 42)

    assert run["checkpoint"]["selection_metric"] == "val_nll"
    assert run["checkpoint"]["selection_mode"] == "min"
    assert run["checkpoint"]["freeze_after_training"] is True


def test_run_preserves_test_protection():

    run = resolve_run_config("full", 42)

    assert run["evaluation"][
        "protocol_lock_required_for_test"
    ] is True


def test_resolve_run_with_custom_config(
    tmp_path,
    valid_config,
):

    valid_config["runtime"]["num_workers"] = 2

    path = write_config(
        tmp_path,
        valid_config,
    )

    run = resolve_run_config(
        mode="full",
        seed=42,
        config_path=path,
    )

    assert run["runtime"]["num_workers"] == 2
    assert run["requires_cuda"] is True
