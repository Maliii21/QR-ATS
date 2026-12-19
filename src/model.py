"""CIFAR-10 ResNet-18 backbone for QR-ATS."""

from pathlib import Path

import torch
import yaml

from torch import nn
from torchvision.models import resnet18

from src.contracts import (
    IMAGE_SHAPE,
    LOGIT_DIM,
    NUM_CLASSES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BACKBONE_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "backbone.yaml"
)

MODEL_INPUT_SHAPE = (
    IMAGE_SHAPE[2],
    IMAGE_SHAPE[0],
    IMAGE_SHAPE[1],
)


def load_model_config(
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> dict:
    """Load and validate the fixed backbone configuration."""

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "Backbone configuration must be a dictionary."
        )

    dataset = config.get("dataset")
    model = config.get("model")

    if not isinstance(dataset, dict):
        raise ValueError(
            "Dataset configuration is missing or invalid."
        )

    if not isinstance(model, dict):
        raise ValueError(
            "Model configuration is missing or invalid."
        )

    if dataset.get("name") != "CIFAR-10":
        raise ValueError(
            "The backbone requires CIFAR-10."
        )

    expected_dataset_values = {
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SHAPE[0],
        "channels": IMAGE_SHAPE[2],
    }

    for field, expected in expected_dataset_values.items():
        value = dataset.get(field)

        if type(value) is not int or value != expected:
            raise ValueError(
                f"Invalid dataset {field}: "
                f"expected {expected}, got {value}."
            )

    if model.get("architecture") != "resnet18":
        raise ValueError(
            "Only ResNet-18 is supported."
        )

    if model.get("pretrained") is not False:
        raise ValueError(
            "Pretrained weights must be disabled."
        )

    num_classes = model.get("num_classes")

    if (
        type(num_classes) is not int
        or num_classes != NUM_CLASSES
        or num_classes != LOGIT_DIM
    ):
        raise ValueError(
            f"Model must produce {NUM_CLASSES} logits."
        )

    first_conv = model.get("first_conv")

    if not isinstance(first_conv, dict):
        raise ValueError(
            "First convolution configuration is invalid."
        )

    expected_conv_values = {
        "kernel_size": 3,
        "stride": 1,
        "padding": 1,
    }

    for field, expected in expected_conv_values.items():
        value = first_conv.get(field)

        if type(value) is not int or value != expected:
            raise ValueError(
                f"Invalid first convolution {field}: "
                f"expected {expected}, got {value}."
            )

    if model.get("initial_maxpool") is not False:
        raise ValueError(
            "Initial max pooling must be disabled."
        )

    return {
        "architecture": model["architecture"],
        "pretrained": model["pretrained"],
        "num_classes": num_classes,
        "input_channels": dataset["channels"],
        "image_size": dataset["image_size"],
        "first_conv": {
            "kernel_size": first_conv["kernel_size"],
            "stride": first_conv["stride"],
            "padding": first_conv["padding"],
        },
        "initial_maxpool": model["initial_maxpool"],
    }

def build_model(
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> nn.Module:
    """Construct a randomly initialized CIFAR-10 ResNet-18."""

    config = load_model_config(config_path)

    model = resnet18(
        weights=None,
        num_classes=config["num_classes"],
    )

    conv_config = config["first_conv"]

    model.conv1 = nn.Conv2d(
        in_channels=config["input_channels"],
        out_channels=64,
        kernel_size=conv_config["kernel_size"],
        stride=conv_config["stride"],
        padding=conv_config["padding"],
        bias=False,
    )

    nn.init.kaiming_normal_(
        model.conv1.weight,
        mode="fan_out",
        nonlinearity="relu",
    )

    model.maxpool = nn.Identity()

    return model

def validate_model_input_batch(
    images: torch.Tensor,
) -> None:
    """Validate a batch of normalized CIFAR-10 model inputs."""

    if not isinstance(images, torch.Tensor):
        raise TypeError(
            "Model inputs must be a PyTorch tensor."
        )

    if images.ndim != 4:
        raise ValueError(
            "Model inputs must have shape "
            "(B, 3, 32, 32)."
        )

    if images.shape[0] <= 0:
        raise ValueError(
            "Model input batch must not be empty."
        )

    if tuple(images.shape[1:]) != MODEL_INPUT_SHAPE:
        raise ValueError(
            f"Invalid model input shape: "
            f"expected (B, {MODEL_INPUT_SHAPE}), "
            f"got {tuple(images.shape)}."
        )

    if images.dtype != torch.float32:
        raise TypeError(
            "Model inputs must have dtype torch.float32."
        )

    if not images.is_contiguous():
        raise ValueError(
            "Model inputs must be contiguous."
        )

    if not torch.isfinite(images).all().item():
        raise ValueError(
            "Model inputs contain NaN or infinite values."
        )

def validate_model_logits(
    logits: torch.Tensor,
    expected_batch_size: int,
) -> None:
    """Validate batched raw logits produced by the backbone."""

    if (
        type(expected_batch_size) is not int
        or expected_batch_size <= 0
    ):
        raise ValueError(
            "Expected batch size must be a positive integer."
        )

    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            "Model logits must be a PyTorch tensor."
        )

    expected_shape = (
        expected_batch_size,
        LOGIT_DIM,
    )

    if tuple(logits.shape) != expected_shape:
        raise ValueError(
            f"Invalid logits shape: "
            f"expected {expected_shape}, "
            f"got {tuple(logits.shape)}."
        )

    if logits.dtype != torch.float32:
        raise TypeError(
            "Model logits must have dtype torch.float32."
        )

    if not torch.isfinite(logits).all().item():
        raise ValueError(
            "Model logits contain NaN or infinite values."
        )

def forward_logits(
    model: nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """Run a validated forward pass and return raw logits."""

    if not isinstance(model, nn.Module):
        raise TypeError(
            "Model must be a PyTorch nn.Module."
        )

    validate_model_input_batch(images)

    logits = model(images)

    validate_model_logits(
        logits,
        expected_batch_size=images.shape[0],
    )

    if logits.device != images.device:
        raise ValueError(
            "Model logits and inputs must be "
            "on the same device."
        )

    return logits
