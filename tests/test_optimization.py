
"""Tests for QR-ATS optimization components."""

import copy
import math

import pytest
import torch

from torch import nn
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.model import build_model
from src.training_config import resolve_run_config

from src.optimization import (
    build_loss_function,
    validate_optimizer_config,
    validate_trainable_parameters,
    build_optimizer,
    validate_scheduler_config,
    get_current_learning_rate,
    build_scheduler,
    expected_learning_rate,
    build_optimization_components,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def valid_run():

    return resolve_run_config(
        mode="full",
        seed=42,
    )


@pytest.fixture
def toy_model():
    """Small model used only for component tests."""

    return nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 10),
    )


@pytest.fixture
def valid_optimizer(
    toy_model,
    valid_run,
):

    return build_optimizer(
        toy_model,
        valid_run["optimizer"],
    )


@pytest.fixture(scope="module")
def backbone_components():
    """Construct the real backbone without training."""

    model = build_model()

    run = resolve_run_config(
        mode="full",
        seed=42,
    )

    before = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }

    components = build_optimization_components(
        model,
        run,
    )

    return model, components, before


# ============================================================
# 1. Loss function tests
# ============================================================


def test_default_loss_function():

    criterion = build_loss_function()

    assert isinstance(
        criterion,
        nn.CrossEntropyLoss,
    )

    assert criterion.reduction == "mean"
    assert criterion.label_smoothing == 0.0
    assert criterion.weight is None


def test_explicit_loss_function():

    criterion = build_loss_function(
        "cross_entropy"
    )

    assert isinstance(
        criterion,
        nn.CrossEntropyLoss,
    )


@pytest.mark.parametrize(
    "loss_name",
    [
        "mse",
        "bce",
        "nll",
        "CrossEntropyLoss",
        "",
        None,
        True,
        42,
    ],
)
def test_invalid_loss_function(loss_name):

    with pytest.raises(ValueError):

        build_loss_function(loss_name)


def test_uniform_logits_cross_entropy():

    criterion = build_loss_function()

    logits = torch.zeros(
        4,
        10,
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    with torch.inference_mode():

        loss = criterion(logits, labels)

    assert loss.item() == pytest.approx(
        math.log(10),
        abs=1e-6,
    )


def test_cross_entropy_matches_manual_nll():

    criterion = build_loss_function()

    logits = torch.tensor(
        [
            [2.0, 1.0, -1.0],
            [-1.0, 0.5, 3.0],
            [1.0, 2.0, 0.0],
        ],
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [0, 2, 1],
        dtype=torch.long,
    )

    with torch.inference_mode():

        actual = criterion(
            logits,
            labels,
        )

        log_probabilities = torch.log_softmax(
            logits,
            dim=1,
        )

        expected = -log_probabilities[
            torch.arange(3),
            labels,
        ].mean()

    assert actual.item() == pytest.approx(
        expected.item(),
        abs=1e-6,
    )


def test_cross_entropy_large_logits_is_finite():

    criterion = build_loss_function()

    logits = torch.tensor(
        [
            [1000.0, -1000.0, 0.0],
            [-1000.0, 1000.0, 0.0],
        ],
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [1, 0],
        dtype=torch.long,
    )

    with torch.inference_mode():

        loss = criterion(
            logits,
            labels,
        )

    assert torch.isfinite(loss).item()

    assert loss.item() == pytest.approx(
        2000.0,
        abs=1e-5,
    )


def test_loss_does_not_modify_logits():

    criterion = build_loss_function()

    logits = torch.randn(4, 10)

    original = logits.clone()

    labels = torch.tensor(
        [0, 1, 2, 3],
        dtype=torch.long,
    )

    with torch.inference_mode():

        criterion(logits, labels)

    assert torch.equal(
        logits,
        original,
    )


# ============================================================
# 2. Optimizer configuration tests
# ============================================================


def test_valid_optimizer_configuration(
    valid_run,
):

    result = validate_optimizer_config(
        valid_run["optimizer"]
    )

    assert result == {
        "name": "SGD",
        "learning_rate": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
    }


@pytest.mark.parametrize(
    "config",
    [
        None,
        [],
        "SGD",
        42,
    ],
)
def test_invalid_optimizer_config_type(config):

    with pytest.raises(ValueError):

        validate_optimizer_config(config)


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "learning_rate",
        "momentum",
        "weight_decay",
    ],
)
def test_missing_optimizer_field(
    valid_run,
    field,
):

    config = valid_run["optimizer"]

    del config[field]

    with pytest.raises(ValueError):

        validate_optimizer_config(config)


@pytest.mark.parametrize(
    "field, value",
    [
        ("name", "Adam"),
        ("name", "AdamW"),
        ("name", None),
        ("learning_rate", 0.01),
        ("learning_rate", 0.0),
        ("learning_rate", -0.1),
        ("learning_rate", True),
        ("learning_rate", "0.1"),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("momentum", 0.5),
        ("momentum", 0.0),
        ("momentum", True),
        ("momentum", float("nan")),
        ("weight_decay", 0.0),
        ("weight_decay", -0.001),
        ("weight_decay", 0.01),
        ("weight_decay", float("inf")),
    ],
)
def test_invalid_optimizer_values(
    valid_run,
    field,
    value,
):

    config = valid_run["optimizer"]

    config[field] = value

    with pytest.raises(ValueError):

        validate_optimizer_config(config)


def test_optimizer_validation_preserves_input(
    valid_run,
):

    config = valid_run["optimizer"]

    original = copy.deepcopy(config)

    validate_optimizer_config(config)

    assert config == original


def test_optimizer_validation_independent_result(
    valid_run,
):

    config = valid_run["optimizer"]

    result = validate_optimizer_config(config)

    result["learning_rate"] = 0.5

    assert config["learning_rate"] == 0.1


# ============================================================
# 3. Trainable parameter validation tests
# ============================================================


def test_valid_trainable_parameters(toy_model):

    parameters = validate_trainable_parameters(
        toy_model
    )

    expected = list(
        toy_model.parameters()
    )

    assert len(parameters) == len(expected)

    assert [
        id(parameter)
        for parameter in parameters
    ] == [
        id(parameter)
        for parameter in expected
    ]


@pytest.mark.parametrize(
    "model",
    [
        None,
        {},
        "resnet18",
        42,
    ],
)
def test_invalid_model_type(model):

    with pytest.raises(TypeError):

        validate_trainable_parameters(model)


def test_model_without_parameters():

    model = nn.Identity()

    with pytest.raises(
        ValueError,
        match="no parameters",
    ):

        validate_trainable_parameters(model)


def test_fully_frozen_model(toy_model):

    for parameter in toy_model.parameters():

        parameter.requires_grad_(False)

    with pytest.raises(
        ValueError,
        match="must be trainable",
    ):

        validate_trainable_parameters(
            toy_model
        )


def test_partially_frozen_model(toy_model):

    parameter = next(
        toy_model.parameters()
    )

    parameter.requires_grad_(False)

    with pytest.raises(ValueError):

        validate_trainable_parameters(
            toy_model
        )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float64,
        torch.float16,
        torch.bfloat16,
    ],
)
def test_invalid_parameter_dtype(
    toy_model,
    dtype,
):

    toy_model.to(dtype=dtype)

    with pytest.raises(
        TypeError,
        match="float32",
    ):

        validate_trainable_parameters(
            toy_model
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_nonfinite_model_parameters(
    toy_model,
    value,
):

    parameter = next(
        toy_model.parameters()
    )

    with torch.no_grad():

        parameter.view(-1)[0] = value

    with pytest.raises(
        ValueError,
        match="finite",
    ):

        validate_trainable_parameters(
            toy_model
        )


def test_mixed_parameter_devices():

    model = nn.Module()

    model.register_parameter(
        "cpu_parameter",
        nn.Parameter(
            torch.ones(2)
        ),
    )

    model.register_parameter(
        "meta_parameter",
        nn.Parameter(
            torch.empty(
                2,
                device="meta",
            )
        ),
    )

    with pytest.raises(
        ValueError,
        match="same device",
    ):

        validate_trainable_parameters(model)


def test_parameter_validation_preserves_values(
    toy_model,
):

    before = [
        parameter.detach().clone()
        for parameter in toy_model.parameters()
    ]

    validate_trainable_parameters(
        toy_model
    )

    for original, parameter in zip(
        before,
        toy_model.parameters(),
    ):

        assert torch.equal(
            original,
            parameter,
        )


# ============================================================
# 4. Optimizer factory tests
# ============================================================


def test_optimizer_type(valid_optimizer):

    assert isinstance(
        valid_optimizer,
        SGD,
    )


def test_optimizer_single_parameter_group(
    valid_optimizer,
):

    assert len(
        valid_optimizer.param_groups
    ) == 1


def test_optimizer_hyperparameters(
    valid_optimizer,
):

    group = valid_optimizer.param_groups[0]

    assert group["lr"] == 0.1
    assert group["momentum"] == 0.9
    assert group["weight_decay"] == 0.0005
    assert group["dampening"] == 0.0
    assert group["nesterov"] is False
    assert group["maximize"] is False
    assert group["foreach"] is False
    assert group["differentiable"] is False
    assert group["fused"] is False


def test_optimizer_parameter_identity(
    toy_model,
    valid_optimizer,
):

    model_ids = {
        id(parameter)
        for parameter in toy_model.parameters()
    }

    optimizer_ids = {
        id(parameter)
        for group in valid_optimizer.param_groups
        for parameter in group["params"]
    }

    assert model_ids == optimizer_ids


def test_optimizer_has_no_duplicate_parameters(
    valid_optimizer,
):

    parameters = [
        parameter
        for group in valid_optimizer.param_groups
        for parameter in group["params"]
    ]

    assert len(parameters) == len({
        id(parameter)
        for parameter in parameters
    })


def test_optimizer_initial_state_is_empty(
    valid_optimizer,
):

    assert len(
        valid_optimizer.state
    ) == 0


def test_optimizer_factory_preserves_model(
    toy_model,
    valid_run,
):

    before = copy.deepcopy(
        toy_model.state_dict()
    )

    build_optimizer(
        toy_model,
        valid_run["optimizer"],
    )

    for name, tensor in (
        toy_model.state_dict().items()
    ):

        assert torch.equal(
            tensor,
            before[name],
        )


def test_optimizer_factory_creates_no_gradients(
    toy_model,
    valid_optimizer,
):

    assert all(
        parameter.grad is None
        for parameter in toy_model.parameters()
    )


def test_optimizer_rejects_invalid_config(
    toy_model,
    valid_run,
):

    config = valid_run["optimizer"]

    config["name"] = "Adam"

    with pytest.raises(ValueError):

        build_optimizer(
            toy_model,
            config,
        )


def test_optimizer_rejects_frozen_model(
    toy_model,
    valid_run,
):

    toy_model.requires_grad_(False)

    with pytest.raises(ValueError):

        build_optimizer(
            toy_model,
            valid_run["optimizer"],
        )


# ============================================================
# 5. Scheduler configuration tests
# ============================================================


def test_valid_scheduler_configuration(
    valid_run,
):

    result = validate_scheduler_config(
        valid_run["scheduler"]
    )

    assert result == {
        "name": "cosine_annealing",
        "t_max": 60,
        "eta_min": 0.0,
    }


@pytest.mark.parametrize(
    "config",
    [
        None,
        [],
        "cosine_annealing",
        42,
    ],
)
def test_invalid_scheduler_config_type(config):

    with pytest.raises(ValueError):

        validate_scheduler_config(config)


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "t_max",
        "eta_min",
    ],
)
def test_missing_scheduler_field(
    valid_run,
    field,
):

    config = valid_run["scheduler"]

    del config[field]

    with pytest.raises(ValueError):

        validate_scheduler_config(config)


@pytest.mark.parametrize(
    "field, value",
    [
        ("name", "step"),
        ("name", "exponential"),
        ("name", None),
        ("t_max", 2),
        ("t_max", 0),
        ("t_max", -1),
        ("t_max", 100),
        ("t_max", 60.0),
        ("t_max", True),
        ("eta_min", 0.01),
        ("eta_min", -0.01),
        ("eta_min", True),
        ("eta_min", "0.0"),
        ("eta_min", float("nan")),
        ("eta_min", float("inf")),
    ],
)
def test_invalid_scheduler_values(
    valid_run,
    field,
    value,
):

    config = valid_run["scheduler"]

    config[field] = value

    with pytest.raises(ValueError):

        validate_scheduler_config(config)


def test_scheduler_validation_preserves_input(
    valid_run,
):

    config = valid_run["scheduler"]

    original = copy.deepcopy(config)

    validate_scheduler_config(config)

    assert config == original


def test_scheduler_validation_independent_result(
    valid_run,
):

    config = valid_run["scheduler"]

    result = validate_scheduler_config(config)

    result["t_max"] = 2

    assert config["t_max"] == 60


# ============================================================
# 6. Learning rate inspection tests
# ============================================================


def test_get_initial_learning_rate(
    valid_optimizer,
):

    assert get_current_learning_rate(
        valid_optimizer
    ) == 0.1


@pytest.mark.parametrize(
    "learning_rate",
    [
        0.0,
        0.01,
        0.05,
        0.1,
    ],
)
def test_get_valid_learning_rate(
    valid_optimizer,
    learning_rate,
):

    valid_optimizer.param_groups[0]["lr"] = (
        learning_rate
    )

    result = get_current_learning_rate(
        valid_optimizer
    )

    assert result == learning_rate
    assert type(result) is float


@pytest.mark.parametrize(
    "learning_rate",
    [
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        None,
        "0.1",
        torch.tensor(0.1),
    ],
)
def test_get_invalid_learning_rate(
    valid_optimizer,
    learning_rate,
):

    valid_optimizer.param_groups[0]["lr"] = (
        learning_rate
    )

    with pytest.raises(ValueError):

        get_current_learning_rate(
            valid_optimizer
        )


@pytest.mark.parametrize(
    "optimizer",
    [
        None,
        {},
        "SGD",
    ],
)
def test_learning_rate_invalid_optimizer_type(
    optimizer,
):

    with pytest.raises(TypeError):

        get_current_learning_rate(
            optimizer
        )


def test_learning_rate_rejects_adam(toy_model):

    optimizer = Adam(
        toy_model.parameters(),
        lr=0.1,
    )

    with pytest.raises(TypeError):

        get_current_learning_rate(
            optimizer
        )


def test_learning_rate_empty_parameter_groups(
    valid_optimizer,
):

    valid_optimizer.param_groups.clear()

    with pytest.raises(
        ValueError,
        match="no parameter groups",
    ):

        get_current_learning_rate(
            valid_optimizer
        )


def test_learning_rate_equal_parameter_groups():

    model = nn.Linear(4, 10)

    optimizer = SGD(
        [
            {
                "params": [model.weight],
                "lr": 0.1,
            },
            {
                "params": [model.bias],
                "lr": 0.1,
            },
        ],
        lr=0.1,
    )

    assert get_current_learning_rate(
        optimizer
    ) == 0.1


def test_learning_rate_unequal_parameter_groups():

    model = nn.Linear(4, 10)

    optimizer = SGD(
        [
            {
                "params": [model.weight],
                "lr": 0.1,
            },
            {
                "params": [model.bias],
                "lr": 0.01,
            },
        ],
        lr=0.1,
    )

    with pytest.raises(
        ValueError,
        match="same learning rate",
    ):

        get_current_learning_rate(
            optimizer
        )


# ============================================================
# 7. Scheduler factory tests
# ============================================================


def test_scheduler_type(
    valid_optimizer,
    valid_run,
):

    scheduler = build_scheduler(
        valid_optimizer,
        valid_run["scheduler"],
    )

    assert isinstance(
        scheduler,
        CosineAnnealingLR,
    )


def test_scheduler_hyperparameters(
    valid_optimizer,
    valid_run,
):

    scheduler = build_scheduler(
        valid_optimizer,
        valid_run["scheduler"],
    )

    assert scheduler.T_max == 60
    assert scheduler.eta_min == 0.0
    assert scheduler.last_epoch == 0


def test_scheduler_optimizer_identity(
    valid_optimizer,
    valid_run,
):

    scheduler = build_scheduler(
        valid_optimizer,
        valid_run["scheduler"],
    )

    assert scheduler.optimizer is valid_optimizer


def test_scheduler_initial_learning_rate(
    valid_optimizer,
    valid_run,
):

    scheduler = build_scheduler(
        valid_optimizer,
        valid_run["scheduler"],
    )

    assert scheduler.get_last_lr() == [0.1]

    assert scheduler.base_lrs == [0.1]

    assert get_current_learning_rate(
        valid_optimizer
    ) == 0.1


def test_scheduler_rejects_adam(
    toy_model,
    valid_run,
):

    optimizer = Adam(
        toy_model.parameters(),
        lr=0.1,
    )

    with pytest.raises(TypeError):

        build_scheduler(
            optimizer,
            valid_run["scheduler"],
        )


@pytest.mark.parametrize(
    "learning_rate",
    [
        0.0,
        0.01,
        0.05,
        0.2,
    ],
)
def test_scheduler_rejects_noninitial_lr(
    valid_optimizer,
    valid_run,
    learning_rate,
):

    valid_optimizer.param_groups[0]["lr"] = (
        learning_rate
    )

    with pytest.raises(
        ValueError,
        match="initial",
    ):

        build_scheduler(
            valid_optimizer,
            valid_run["scheduler"],
        )


def test_scheduler_rejects_invalid_config(
    valid_optimizer,
    valid_run,
):

    config = valid_run["scheduler"]

    config["t_max"] = 2

    with pytest.raises(ValueError):

        build_scheduler(
            valid_optimizer,
            config,
        )


def test_scheduler_factory_preserves_weights(
    toy_model,
    valid_optimizer,
    valid_run,
):

    before = copy.deepcopy(
        toy_model.state_dict()
    )

    build_scheduler(
        valid_optimizer,
        valid_run["scheduler"],
    )

    for name, tensor in (
        toy_model.state_dict().items()
    ):

        assert torch.equal(
            tensor,
            before[name],
        )


# ============================================================
# 8. Theoretical cosine schedule tests
# ============================================================


@pytest.mark.parametrize(
    "epoch, expected",
    [
        (0, 0.1),
        (1, 0.0999314767),
        (2, 0.0997260948),
        (10, 0.0933012702),
        (15, 0.0853553391),
        (20, 0.075),
        (30, 0.05),
        (40, 0.025),
        (45, 0.0146446609),
        (50, 0.0066987298),
        (59, 0.0000685233),
        (60, 0.0),
    ],
)
def test_expected_learning_rate_values(
    epoch,
    expected,
):

    assert expected_learning_rate(
        epoch
    ) == pytest.approx(
        expected,
        abs=1e-9,
    )


@pytest.mark.parametrize(
    "epoch",
    [
        True,
        False,
        2.0,
        "2",
        None,
    ],
)
def test_expected_learning_rate_invalid_type(
    epoch,
):

    with pytest.raises(TypeError):

        expected_learning_rate(epoch)


@pytest.mark.parametrize(
    "epoch",
    [
        -1,
        -100,
        61,
        100,
    ],
)
def test_expected_learning_rate_invalid_range(
    epoch,
):

    with pytest.raises(ValueError):

        expected_learning_rate(epoch)


def test_cosine_schedule_is_finite():

    schedule = [
        expected_learning_rate(epoch)
        for epoch in range(61)
    ]

    assert all(
        math.isfinite(value)
        for value in schedule
    )


def test_cosine_schedule_bounds():

    schedule = [
        expected_learning_rate(epoch)
        for epoch in range(61)
    ]

    assert all(
        0.0 <= value <= 0.1
        for value in schedule
    )


def test_cosine_schedule_strictly_decreasing():

    schedule = [
        expected_learning_rate(epoch)
        for epoch in range(61)
    ]

    assert all(
        schedule[index] > schedule[index + 1]
        for index in range(60)
    )


def test_cosine_schedule_symmetry():

    for epoch in range(61):

        total = (
            expected_learning_rate(epoch)
            + expected_learning_rate(60 - epoch)
        )

        assert total == pytest.approx(
            0.1,
            abs=1e-12,
        )


# ============================================================
# 9. Combined optimization factory tests
# ============================================================


@pytest.mark.parametrize(
    "mode, seed",
    [
        ("pilot", 42),
        ("full", 42),
        ("full", 123),
        ("full", 2026),
    ],
)
def test_combined_factory_all_runs(
    toy_model,
    mode,
    seed,
):

    run = resolve_run_config(
        mode=mode,
        seed=seed,
    )

    result = build_optimization_components(
        toy_model,
        run,
    )

    assert set(result) == {
        "criterion",
        "optimizer",
        "scheduler",
    }

    assert isinstance(
        result["criterion"],
        nn.CrossEntropyLoss,
    )

    assert isinstance(
        result["optimizer"],
        SGD,
    )

    assert isinstance(
        result["scheduler"],
        CosineAnnealingLR,
    )

    assert result["scheduler"].T_max == 60

    assert (
        result["scheduler"].optimizer
        is result["optimizer"]
    )


@pytest.mark.parametrize(
    "field",
    [
        "loss",
        "optimizer",
        "scheduler",
    ],
)
def test_combined_factory_missing_field(
    toy_model,
    valid_run,
    field,
):

    del valid_run[field]

    with pytest.raises(ValueError):

        build_optimization_components(
            toy_model,
            valid_run,
        )


@pytest.mark.parametrize(
    "config",
    [
        None,
        [],
        "invalid",
        42,
    ],
)
def test_combined_factory_invalid_config_type(
    toy_model,
    config,
):

    with pytest.raises(ValueError):

        build_optimization_components(
            toy_model,
            config,
        )


@pytest.mark.parametrize(
    "section, field, value",
    [
        ("optimizer", "name", "Adam"),
        ("optimizer", "learning_rate", 0.01),
        ("scheduler", "name", "step"),
        ("scheduler", "t_max", 2),
    ],
)
def test_combined_factory_invalid_nested_config(
    toy_model,
    valid_run,
    section,
    field,
    value,
):

    valid_run[section][field] = value

    with pytest.raises(ValueError):

        build_optimization_components(
            toy_model,
            valid_run,
        )


def test_combined_factory_invalid_loss(
    toy_model,
    valid_run,
):

    valid_run["loss"] = "mse"

    with pytest.raises(ValueError):

        build_optimization_components(
            toy_model,
            valid_run,
        )


def test_combined_factory_preserves_run_config(
    toy_model,
    valid_run,
):

    original = copy.deepcopy(valid_run)

    build_optimization_components(
        toy_model,
        valid_run,
    )

    assert valid_run == original


def test_combined_factory_independent_objects(
    toy_model,
    valid_run,
):

    first = build_optimization_components(
        toy_model,
        valid_run,
    )

    second = build_optimization_components(
        toy_model,
        valid_run,
    )

    assert (
        first["criterion"]
        is not second["criterion"]
    )

    assert (
        first["optimizer"]
        is not second["optimizer"]
    )

    assert (
        first["scheduler"]
        is not second["scheduler"]
    )


def test_combined_factory_no_optimizer_updates(
    toy_model,
    valid_run,
):

    before = copy.deepcopy(
        toy_model.state_dict()
    )

    components = build_optimization_components(
        toy_model,
        valid_run,
    )

    assert len(
        components["optimizer"].state
    ) == 0

    for name, tensor in (
        toy_model.state_dict().items()
    ):

        assert torch.equal(
            tensor,
            before[name],
        )

    assert all(
        parameter.grad is None
        for parameter in toy_model.parameters()
    )


# ============================================================
# 10. Real ResNet-18 integration tests
# ============================================================


def test_backbone_optimizer_parameter_count(
    backbone_components,
):

    model, components, _ = backbone_components

    optimizer = components["optimizer"]

    count = sum(
        parameter.numel()
        for group in optimizer.param_groups
        for parameter in group["params"]
    )

    assert count == 11_173_962

    assert count == sum(
        parameter.numel()
        for parameter in model.parameters()
    )


def test_backbone_optimizer_parameter_tensors(
    backbone_components,
):

    model, components, _ = backbone_components

    parameters = [
        parameter
        for group in (
            components["optimizer"].param_groups
        )
        for parameter in group["params"]
    ]

    assert len(parameters) == 62

    assert {
        id(parameter)
        for parameter in parameters
    } == {
        id(parameter)
        for parameter in model.parameters()
    }


def test_backbone_weights_and_buffers_unchanged(
    backbone_components,
):

    model, _, before = backbone_components

    for name, tensor in (
        model.state_dict().items()
    ):

        assert torch.equal(
            tensor,
            before[name],
        )


def test_backbone_has_no_gradients(
    backbone_components,
):

    model, _, _ = backbone_components

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )


def test_backbone_optimizer_state_empty(
    backbone_components,
):

    _, components, _ = backbone_components

    assert len(
        components["optimizer"].state
    ) == 0


def test_backbone_scheduler_initial_state(
    backbone_components,
):

    _, components, _ = backbone_components

    scheduler = components["scheduler"]

    assert scheduler.T_max == 60
    assert scheduler.last_epoch == 0
    assert scheduler.get_last_lr() == [0.1]


def test_backbone_parameters_remain_trainable(
    backbone_components,
):

    model, _, _ = backbone_components

    assert all(
        parameter.requires_grad
        for parameter in model.parameters()
    )


def test_backbone_remains_on_cpu(
    backbone_components,
):

    model, _, _ = backbone_components

    assert all(
        parameter.device.type == "cpu"
        for parameter in model.parameters()
    )
