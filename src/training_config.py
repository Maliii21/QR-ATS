"""Training configuration for the QR-ATS backbone."""

import math

from pathlib import Path

import yaml

from src.contracts import SPLIT_COUNTS

from src.seed import MODEL_SEEDS

from src.model import (
    DEFAULT_BACKBONE_CONFIG_PATH,
    load_model_config,
)

from src.data import load_dataloader_config


# ============================================================
# Fixed experimental protocol
# ============================================================


TRAIN_SPLIT = "classifier_train"

VALIDATION_SPLIT = "classifier_val"

FULL_EPOCHS = 60

PILOT_EPOCHS = 2

PILOT_SEED = 42

BATCH_SIZE = 128

LOSS_NAME = "cross_entropy"

OPTIMIZER_NAME = "SGD"

LEARNING_RATE = 0.1

MOMENTUM = 0.9

WEIGHT_DECAY = 0.0005

SCHEDULER_NAME = "cosine_annealing"

SCHEDULER_T_MAX = 60

ETA_MIN = 0.0

SELECTION_METRIC = "val_nll"

SELECTION_MODE = "min"

TRAINING_MODES = (
    "pilot",
    "full",
)
# ============================================================
# Configuration validation helpers
# ============================================================


def require_mapping(value, name: str) -> dict:
    """Require a dictionary configuration section."""

    if not isinstance(value, dict):

        raise ValueError(
            f"{name} must be a dictionary."
        )

    return value


def require_field(
    mapping: dict,
    field: str,
    section: str,
):
    """Require an explicitly defined configuration field."""

    if field not in mapping:

        raise ValueError(
            f"Missing configuration field: "
            f"{section}.{field}"
        )

    return mapping[field]


def require_exact_integer(
    value,
    expected: int,
    name: str,
) -> int:
    """Validate a fixed integer protocol value."""

    if type(value) is not int:

        raise ValueError(
            f"{name} must be an integer."
        )

    if value != expected:

        raise ValueError(
            f"{name} must equal {expected}; "
            f"received {value}."
        )

    return value


def require_exact_number(
    value,
    expected: float,
    name: str,
) -> float:
    """Validate a finite numeric protocol value."""

    if type(value) not in (int, float):

        raise ValueError(
            f"{name} must be numeric."
        )

    try:
        numeric_value = float(value)

    except (OverflowError, ValueError) as error:

        raise ValueError(
            f"{name} must be a finite number."
        ) from error

    if not math.isfinite(numeric_value):

        raise ValueError(
            f"{name} must be finite."
        )

    if numeric_value != expected:

        raise ValueError(
            f"{name} must equal {expected}; "
            f"received {numeric_value}."
        )

    return numeric_value


def require_exact_string(
    value,
    expected: str,
    name: str,
) -> str:
    """Validate a fixed string protocol value."""

    if not isinstance(value, str):

        raise ValueError(
            f"{name} must be a string."
        )

    if value != expected:

        raise ValueError(
            f"{name} must equal {expected!r}; "
            f"received {value!r}."
        )

    return value


def require_exact_boolean(
    value,
    expected: bool,
    name: str,
) -> bool:
    """Validate a fixed boolean protocol value."""

    if type(value) is not bool:

        raise ValueError(
            f"{name} must be a boolean."
        )

    if value is not expected:

        raise ValueError(
            f"{name} must equal {expected}."
        )

    return value

# ============================================================
# Training section validation
# ============================================================


def validate_training_section(
    training: dict,
) -> dict:
    """Validate the fixed training hyperparameters."""

    training = require_mapping(
        training,
        "training",
    )

    seeds = require_field(
        training,
        "seeds",
        "training",
    )

    if (
        not isinstance(seeds, list)
        or any(type(seed) is not int for seed in seeds)
        or tuple(seeds) != MODEL_SEEDS
    ):

        raise ValueError(
            f"training.seeds must equal "
            f"{list(MODEL_SEEDS)}."
        )

    epochs = require_exact_integer(
        require_field(
            training,
            "epochs",
            "training",
        ),
        FULL_EPOCHS,
        "training.epochs",
    )

    batch_size = require_exact_integer(
        require_field(
            training,
            "batch_size",
            "training",
        ),
        BATCH_SIZE,
        "training.batch_size",
    )

    loss = require_exact_string(
        require_field(
            training,
            "loss",
            "training",
        ),
        LOSS_NAME,
        "training.loss",
    )

    optimizer = require_mapping(
        require_field(
            training,
            "optimizer",
            "training",
        ),
        "training.optimizer",
    )

    optimizer_name = require_exact_string(
        require_field(
            optimizer,
            "name",
            "training.optimizer",
        ),
        OPTIMIZER_NAME,
        "training.optimizer.name",
    )

    learning_rate = require_exact_number(
        require_field(
            optimizer,
            "learning_rate",
            "training.optimizer",
        ),
        LEARNING_RATE,
        "training.optimizer.learning_rate",
    )

    momentum = require_exact_number(
        require_field(
            optimizer,
            "momentum",
            "training.optimizer",
        ),
        MOMENTUM,
        "training.optimizer.momentum",
    )

    weight_decay = require_exact_number(
        require_field(
            optimizer,
            "weight_decay",
            "training.optimizer",
        ),
        WEIGHT_DECAY,
        "training.optimizer.weight_decay",
    )

    scheduler = require_mapping(
        require_field(
            training,
            "scheduler",
            "training",
        ),
        "training.scheduler",
    )

    scheduler_name = require_exact_string(
        require_field(
            scheduler,
            "name",
            "training.scheduler",
        ),
        SCHEDULER_NAME,
        "training.scheduler.name",
    )

    t_max = require_exact_integer(
        require_field(
            scheduler,
            "t_max",
            "training.scheduler",
        ),
        SCHEDULER_T_MAX,
        "training.scheduler.t_max",
    )

    eta_min = require_exact_number(
        require_field(
            scheduler,
            "eta_min",
            "training.scheduler",
        ),
        ETA_MIN,
        "training.scheduler.eta_min",
    )

    return {
        "seeds": tuple(seeds),
        "epochs": epochs,
        "batch_size": batch_size,
        "loss": loss,
        "optimizer": {
            "name": optimizer_name,
            "learning_rate": learning_rate,
            "momentum": momentum,
            "weight_decay": weight_decay,
        },
        "scheduler": {
            "name": scheduler_name,
            "t_max": t_max,
            "eta_min": eta_min,
        },
    }

# ============================================================
# Split configuration validation
# ============================================================


def validate_split_section(splits: dict) -> dict:
    """Validate the fixed experimental data partitions."""

    splits = require_mapping(
        splits,
        "splits",
    )

    seed = require_exact_integer(
        require_field(splits, "seed", "splits"),
        2026,
        "splits.seed",
    )

    stratified = require_exact_boolean(
        require_field(splits, "stratified", "splits"),
        True,
        "splits.stratified",
    )

    counts = {}

    for split, expected_count in SPLIT_COUNTS.items():

        counts[split] = require_exact_integer(
            require_field(splits, split, "splits"),
            expected_count,
            f"splits.{split}",
        )

    return {
        "seed": seed,
        "stratified": stratified,
        "counts": counts,
        "train_split": TRAIN_SPLIT,
        "validation_split": VALIDATION_SPLIT,
    }

# ============================================================
# Checkpoint configuration validation
# ============================================================


def validate_checkpoint_section(
    checkpoint: dict,
) -> dict:
    """Validate checkpoint selection and freezing policies."""

    checkpoint = require_mapping(
        checkpoint,
        "checkpoint",
    )

    selection_metric = require_exact_string(
        require_field(
            checkpoint,
            "selection_metric",
            "checkpoint",
        ),
        SELECTION_METRIC,
        "checkpoint.selection_metric",
    )

    selection_mode = require_exact_string(
        require_field(
            checkpoint,
            "selection_mode",
            "checkpoint",
        ),
        SELECTION_MODE,
        "checkpoint.selection_mode",
    )

    directory = require_exact_string(
        require_field(
            checkpoint,
            "directory",
            "checkpoint",
        ),
        "checkpoints",
        "checkpoint.directory",
    )

    freeze_after_training = require_exact_boolean(
        require_field(
            checkpoint,
            "freeze_after_training",
            "checkpoint",
        ),
        True,
        "checkpoint.freeze_after_training",
    )

    return {
        "selection_metric": selection_metric,
        "selection_mode": selection_mode,
        "directory": directory,
        "freeze_after_training": freeze_after_training,
    }

# ============================================================
# Pilot configuration validation
# ============================================================


def validate_pilot_section(pilot: dict) -> dict:
    """Validate the isolated GPU pilot configuration."""

    pilot = require_mapping(
        pilot,
        "pilot",
    )

    seed = require_exact_integer(
        require_field(pilot, "seed", "pilot"),
        PILOT_SEED,
        "pilot.seed",
    )

    epochs = require_exact_integer(
        require_field(pilot, "epochs", "pilot"),
        PILOT_EPOCHS,
        "pilot.epochs",
    )

    return {
        "seed": seed,
        "epochs": epochs,
    }

# ============================================================
# Runtime configuration validation
# ============================================================


def validate_runtime_section(runtime: dict) -> dict:
    """Validate runtime and reproducibility settings."""

    runtime = require_mapping(
        runtime,
        "runtime",
    )

    device = require_field(
        runtime,
        "device",
        "runtime",
    )

    if (
        not isinstance(device, str)
        or device not in ("auto", "cuda")
    ):

        raise ValueError(
            "runtime.device must be 'auto' or 'cuda'."
        )

    num_workers = require_field(
        runtime,
        "num_workers",
        "runtime",
    )

    if (
        type(num_workers) is not int
        or num_workers < 0
    ):

        raise ValueError(
            "runtime.num_workers must be "
            "a non-negative integer."
        )

    deterministic = require_exact_boolean(
        require_field(
            runtime,
            "deterministic",
            "runtime",
        ),
        True,
        "runtime.deterministic",
    )

    return {
        "device": device,
        "num_workers": num_workers,
        "deterministic": deterministic,
    }

# ============================================================
# Evaluation configuration validation
# ============================================================


def validate_evaluation_section(
    evaluation: dict,
) -> dict:
    """Validate evaluation settings and test protection."""

    evaluation = require_mapping(
        evaluation,
        "evaluation",
    )

    batch_size = require_exact_integer(
        require_field(
            evaluation,
            "batch_size",
            "evaluation",
        ),
        BATCH_SIZE,
        "evaluation.batch_size",
    )

    protocol_lock_required_for_test = (
        require_exact_boolean(
            require_field(
                evaluation,
                "protocol_lock_required_for_test",
                "evaluation",
            ),
            True,
            "evaluation.protocol_lock_required_for_test",
        )
    )

    return {
        "batch_size": batch_size,
        "protocol_lock_required_for_test": (
            protocol_lock_required_for_test
        ),
    }


# ============================================================
# Output configuration validation
# ============================================================


def validate_outputs_section(outputs: dict) -> dict:
    """Validate the configured output locations."""

    outputs = require_mapping(
        outputs,
        "outputs",
    )

    training_logs = require_exact_string(
        require_field(
            outputs,
            "training_logs",
            "outputs",
        ),
        "results/backbone_logs.csv",
        "outputs.training_logs",
    )

    logits_directory = require_exact_string(
        require_field(
            outputs,
            "logits_directory",
            "outputs",
        ),
        "cache/logits",
        "outputs.logits_directory",
    )

    return {
        "training_logs": training_logs,
        "logits_directory": logits_directory,
    }

# ============================================================
# Main training configuration loader
# ============================================================


def load_training_config(
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> dict:
    """Load and validate the backbone training configuration."""

    config_path = Path(config_path)

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    config = require_mapping(
        config,
        "configuration",
    )

    project = require_mapping(
        require_field(
            config,
            "project",
            "configuration",
        ),
        "project",
    )

    project_name = require_exact_string(
        require_field(
            project,
            "name",
            "project",
        ),
        "QR-ATS",
        "project.name",
    )

    model = load_model_config(config_path)

    splits = validate_split_section(
        require_field(config, "splits", "configuration")
    )

    training = validate_training_section(
        require_field(config, "training", "configuration")
    )

    checkpoint = validate_checkpoint_section(
        require_field(config, "checkpoint", "configuration")
    )

    pilot = validate_pilot_section(
        require_field(config, "pilot", "configuration")
    )

    runtime = validate_runtime_section(
        require_field(config, "runtime", "configuration")
    )

    evaluation = validate_evaluation_section(
        require_field(config, "evaluation", "configuration")
    )

    outputs = validate_outputs_section(
        require_field(config, "outputs", "configuration")
    )

    dataloader = load_dataloader_config(
        config_path
    )

    if (
        dataloader["train_batch_size"]
        != training["batch_size"]
    ):

        raise ValueError(
            "Training batch size mismatch."
        )

    if (
        dataloader["evaluation_batch_size"]
        != evaluation["batch_size"]
    ):

        raise ValueError(
            "Evaluation batch size mismatch."
        )

    if (
        dataloader["num_workers"]
        != runtime["num_workers"]
    ):

        raise ValueError(
            "DataLoader worker count mismatch."
        )

    if (
        tuple(dataloader["model_seeds"])
        != training["seeds"]
    ):

        raise ValueError(
            "DataLoader seed configuration mismatch."
        )

    return {
        "project": {
            "name": project_name,
        },
        "model": model,
        "splits": splits,
        "training": training,
        "checkpoint": checkpoint,
        "pilot": pilot,
        "runtime": runtime,
        "evaluation": evaluation,
        "outputs": outputs,
        "dataloader": dataloader,
    }

# ============================================================
# Training run configuration
# ============================================================


def resolve_run_config(
    mode: str,
    seed: int,
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> dict:
    """Resolve an isolated pilot or full training run."""

    if (
        not isinstance(mode, str)
        or mode not in TRAINING_MODES
    ):

        raise ValueError(
            f"Unsupported training mode: {mode!r}"
        )

    if type(seed) is not int:

        raise ValueError(
            "Model seed must be an integer."
        )

    config = load_training_config(
        config_path
    )

    if seed not in config["training"]["seeds"]:

        raise ValueError(
            f"Unregistered model seed: {seed}"
        )

    if mode == "pilot":

        if seed != config["pilot"]["seed"]:

            raise ValueError(
                "Pilot training requires seed 42."
            )

        epochs = config["pilot"]["epochs"]

    else:

        epochs = config["training"]["epochs"]

    run_id = f"{mode}_seed_{seed}"

    return {
        "run_id": run_id,
        "mode": mode,
        "seed": seed,
        "epochs": epochs,
        "train_split": TRAIN_SPLIT,
        "validation_split": VALIDATION_SPLIT,
        "batch_size": config["training"]["batch_size"],
        "loss": config["training"]["loss"],
        "optimizer": dict(
            config["training"]["optimizer"]
        ),
        "scheduler": dict(
            config["training"]["scheduler"]
        ),
        "checkpoint": dict(
            config["checkpoint"]
        ),
        "runtime": dict(
            config["runtime"]
        ),
        "evaluation": dict(
            config["evaluation"]
        ),
        "outputs": dict(
            config["outputs"]
        ),
        "requires_cuda": True,
        "research_eligible": mode == "full",
    }