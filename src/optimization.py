
"""Loss, optimizer, and scheduler factories for QR-ATS."""

import math

import torch

from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.training_config import (
    LOSS_NAME,
    OPTIMIZER_NAME,
    LEARNING_RATE,
    MOMENTUM,
    WEIGHT_DECAY,
    SCHEDULER_NAME,
    SCHEDULER_T_MAX,
    ETA_MIN,
    require_mapping,
    require_field,
    require_exact_string,
    require_exact_integer,
    require_exact_number,
)


# ============================================================
# Loss function factory
# ============================================================


def build_loss_function(
    loss_name: str = LOSS_NAME,
) -> nn.CrossEntropyLoss:
    """Construct the fixed backbone classification loss."""

    require_exact_string(
        loss_name,
        LOSS_NAME,
        "loss",
    )

    return nn.CrossEntropyLoss(
        weight=None,
        reduction="mean",
        label_smoothing=0.0,
    )


# ============================================================
# Optimizer configuration validation
# ============================================================


def validate_optimizer_config(
    config: dict,
) -> dict:
    """Validate the fixed SGD hyperparameters."""

    config = require_mapping(
        config,
        "optimizer",
    )

    name = require_exact_string(
        require_field(
            config,
            "name",
            "optimizer",
        ),
        OPTIMIZER_NAME,
        "optimizer.name",
    )

    learning_rate = require_exact_number(
        require_field(
            config,
            "learning_rate",
            "optimizer",
        ),
        LEARNING_RATE,
        "optimizer.learning_rate",
    )

    momentum = require_exact_number(
        require_field(
            config,
            "momentum",
            "optimizer",
        ),
        MOMENTUM,
        "optimizer.momentum",
    )

    weight_decay = require_exact_number(
        require_field(
            config,
            "weight_decay",
            "optimizer",
        ),
        WEIGHT_DECAY,
        "optimizer.weight_decay",
    )

    return {
        "name": name,
        "learning_rate": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
    }


# ============================================================
# Trainable parameter validation
# ============================================================


def validate_trainable_parameters(
    model: nn.Module,
) -> list:
    """Validate backbone parameters before optimization."""

    if not isinstance(model, nn.Module):

        raise TypeError(
            "Model must be a PyTorch nn.Module."
        )

    parameters = list(model.parameters())

    if not parameters:

        raise ValueError(
            "Model has no parameters."
        )

    if any(
        not parameter.requires_grad
        for parameter in parameters
    ):

        raise ValueError(
            "All backbone parameters must be trainable."
        )

    devices = {
        parameter.device
        for parameter in parameters
    }

    if len(devices) != 1:

        raise ValueError(
            "All model parameters must be on "
            "the same device."
        )

    for parameter in parameters:

        if parameter.dtype != torch.float32:

            raise TypeError(
                "Model parameters must use float32."
            )

        if not torch.isfinite(parameter).all().item():

            raise ValueError(
                "Model parameters must be finite."
            )

    return parameters


# ============================================================
# Optimizer factory
# ============================================================


def build_optimizer(
    model: nn.Module,
    config: dict,
) -> SGD:
    """Construct the protocol-compliant SGD optimizer."""

    config = validate_optimizer_config(
        config
    )

    parameters = validate_trainable_parameters(
        model
    )

    optimizer = SGD(
        parameters,
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
        dampening=0.0,
        nesterov=False,
        maximize=False,
        foreach=False,
        differentiable=False,
        fused=False,
    )

    return optimizer


# ============================================================
# Scheduler configuration validation
# ============================================================


def validate_scheduler_config(
    config: dict,
) -> dict:
    """Validate the fixed cosine annealing schedule."""

    config = require_mapping(
        config,
        "scheduler",
    )

    name = require_exact_string(
        require_field(
            config,
            "name",
            "scheduler",
        ),
        SCHEDULER_NAME,
        "scheduler.name",
    )

    t_max = require_exact_integer(
        require_field(
            config,
            "t_max",
            "scheduler",
        ),
        SCHEDULER_T_MAX,
        "scheduler.t_max",
    )

    eta_min = require_exact_number(
        require_field(
            config,
            "eta_min",
            "scheduler",
        ),
        ETA_MIN,
        "scheduler.eta_min",
    )

    return {
        "name": name,
        "t_max": t_max,
        "eta_min": eta_min,
    }


# ============================================================
# Learning rate inspection
# ============================================================


def get_current_learning_rate(
    optimizer: SGD,
) -> float:
    """Return the shared learning rate of the optimizer."""

    if not isinstance(optimizer, SGD):

        raise TypeError(
            "Optimizer must be torch.optim.SGD."
        )

    if not optimizer.param_groups:

        raise ValueError(
            "Optimizer has no parameter groups."
        )

    learning_rates = []

    for group in optimizer.param_groups:

        value = group["lr"]

        if type(value) not in (int, float):

            raise ValueError(
                "Learning rate must be numeric."
            )

        value = float(value)

        if not math.isfinite(value) or value < 0:

            raise ValueError(
                "Learning rate must be finite "
                "and non-negative."
            )

        learning_rates.append(value)

    if any(
        value != learning_rates[0]
        for value in learning_rates
    ):

        raise ValueError(
            "All optimizer parameter groups must "
            "share the same learning rate."
        )

    return learning_rates[0]


# ============================================================
# Scheduler factory
# ============================================================


def build_scheduler(
    optimizer: SGD,
    config: dict,
) -> CosineAnnealingLR:
    """Construct a fresh cosine annealing scheduler."""

    config = validate_scheduler_config(
        config
    )

    if not isinstance(optimizer, SGD):

        raise TypeError(
            "Scheduler requires an SGD optimizer."
        )

    learning_rate = get_current_learning_rate(
        optimizer
    )

    if learning_rate != LEARNING_RATE:

        raise ValueError(
            "A fresh scheduler requires the initial "
            "protocol learning rate."
        )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config["t_max"],
        eta_min=config["eta_min"],
        last_epoch=-1,
    )

    return scheduler


# ============================================================
# Theoretical learning rate
# ============================================================


def expected_learning_rate(
    completed_epochs: int,
) -> float:
    """Calculate the theoretical cosine learning rate."""

    if type(completed_epochs) is not int:

        raise TypeError(
            "Completed epochs must be an integer."
        )

    if not 0 <= completed_epochs <= SCHEDULER_T_MAX:

        raise ValueError(
            f"Completed epochs must be between "
            f"0 and {SCHEDULER_T_MAX}."
        )

    return ETA_MIN + (
        (LEARNING_RATE - ETA_MIN) / 2.0
    ) * (
        1.0 + math.cos(
            math.pi
            * completed_epochs
            / SCHEDULER_T_MAX
        )
    )


# ============================================================
# Combined optimization factory
# ============================================================


def build_optimization_components(
    model: nn.Module,
    run_config: dict,
) -> dict:
    """Construct fresh loss, optimizer, and scheduler objects."""

    run_config = require_mapping(
        run_config,
        "run_config",
    )

    loss_name = require_field(
        run_config,
        "loss",
        "run_config",
    )

    optimizer_config = require_field(
        run_config,
        "optimizer",
        "run_config",
    )

    scheduler_config = require_field(
        run_config,
        "scheduler",
        "run_config",
    )

    # Validate all configuration sections before
    # constructing optimization objects.

    validate_optimizer_config(
        optimizer_config
    )

    validate_scheduler_config(
        scheduler_config
    )

    criterion = build_loss_function(
        loss_name
    )

    optimizer = build_optimizer(
        model,
        optimizer_config,
    )

    scheduler = build_scheduler(
        optimizer,
        scheduler_config,
    )

    return {
        "criterion": criterion,
        "optimizer": optimizer,
        "scheduler": scheduler,
    }
