
"""Shared data and cache validation contracts for QR-ATS."""

import re
from numbers import Integral
from typing import Iterable, Mapping

import numpy as np

from src.seed import MODEL_SEEDS

# --------------------------------------------------
# Shared constants
# --------------------------------------------------

NUM_CLASSES = 10
IMAGE_SHAPE = (32, 32, 3)
LOGIT_DIM = 10
QUALITY_DIM = 6
LOGIT_SUMMARY_DIM = 13


SPLIT_COUNTS = {
    "classifier_train": 40000,
    "classifier_val": 5000,
    "calibrator_fit": 4000,
    "calibrator_dev": 1000,
    "test": 10000,
}

CORRUPTION_FAMILIES = {
    "clean": ("clean",),
    "noise": (
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
    ),
    "blur": (
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur",
    ),
    "weather": (
        "snow",
        "frost",
        "fog",
        "brightness",
    ),
    "digital": (
        "contrast",
        "elastic_transform",
        "pixelate",
        "jpeg_compression",
    ),
}

CORRUPTION_TO_FAMILY = {
    corruption: family
    for family, corruptions in CORRUPTION_FAMILIES.items()
    for corruption in corruptions
}

QUALITY_FEATURE_NAMES = (
    "brightness",
    "contrast",
    "sharpness",
    "noise",
    "clipping",
    "blockiness",
)


class ContractError(ValueError):
    """Raised when data violates the shared interface."""


# --------------------------------------------------
# Basic validation
# --------------------------------------------------

def is_integer(value) -> bool:
    """Accept Python and NumPy integers, excluding booleans."""

    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
    )


def validate_source_id(source_id: str) -> None:
    """Validate the original CIFAR-10 source identifier."""

    if not isinstance(source_id, str):
        raise ContractError("source_id must be a string.")

    if re.fullmatch(r"(train|test):[0-9]{5}", source_id) is None:
        raise ContractError(f"Invalid source_id: {source_id}")

    origin, index = source_id.split(":")
    index = int(index)

    limit = 50000 if origin == "train" else 10000

    if not 0 <= index < limit:
        raise ContractError(
            f"Source index out of range: {source_id}"
        )


def validate_split(source_id: str, split: str) -> None:
    """Validate source origin against its declared split."""

    validate_source_id(source_id)

    if not isinstance(split, str) or split not in SPLIT_COUNTS:
        raise ContractError(f"Unknown split: {split}")

    origin = source_id.split(":")[0]

    if origin == "test" and split != "test":
        raise ContractError(
            "Official test images must remain in the test split."
        )

    if origin == "train" and split == "test":
        raise ContractError(
            "Official training images cannot enter the test split."
        )


def validate_label(label: int) -> None:
    """Validate the CIFAR-10 class index."""

    if not is_integer(label):
        raise ContractError("Label must be an integer.")

    if not 0 <= label < NUM_CLASSES:
        raise ContractError(f"Invalid class label: {label}")


def validate_corruption(
    corruption_type: str,
    family: str,
    severity: int,
) -> None:
    """Validate corruption name, family, and severity."""

    if (
        not isinstance(corruption_type, str)
        or corruption_type not in CORRUPTION_TO_FAMILY
    ):
        raise ContractError(
            f"Unknown corruption: {corruption_type}"
        )

    expected_family = CORRUPTION_TO_FAMILY[corruption_type]

    if family != expected_family:
        raise ContractError(
            f"Expected family {expected_family}, got {family}."
        )

    if not is_integer(severity):
        raise ContractError("Severity must be an integer.")

    if corruption_type == "clean":
        if severity != 0:
            raise ContractError(
                "Clean images must have severity 0."
            )
    elif not 1 <= severity <= 5:
        raise ContractError(
            "Corrupted images must have severity 1 to 5."
        )


# --------------------------------------------------
# Array validation
# --------------------------------------------------

def validate_image(image_rgb: np.ndarray) -> None:
    """Validate a raw RGB CIFAR-10 image."""

    if not isinstance(image_rgb, np.ndarray):
        raise ContractError("Image must be a NumPy array.")

    if image_rgb.shape != IMAGE_SHAPE:
        raise ContractError(
            f"Expected image shape {IMAGE_SHAPE}, "
            f"got {image_rgb.shape}."
        )

    if image_rgb.dtype != np.uint8:
        raise ContractError("Image dtype must be uint8.")


def validate_vector(
    values: np.ndarray,
    expected_dim: int,
    name: str,
) -> None:
    """Validate a finite float32 feature vector."""

    if not isinstance(values, np.ndarray):
        raise ContractError(f"{name} must be a NumPy array.")

    if values.shape != (expected_dim,):
        raise ContractError(
            f"{name} must have shape ({expected_dim},), "
            f"got {values.shape}."
        )

    if values.dtype != np.float32:
        raise ContractError(f"{name} dtype must be float32.")

    if not np.isfinite(values).all():
        raise ContractError(
            f"{name} contains NaN or infinite values."
        )


def validate_logits(logits: np.ndarray) -> None:
    """Validate a single raw logit vector."""

    validate_vector(logits, LOGIT_DIM, "Logits")


def validate_quality_features(
    quality_features: np.ndarray,
) -> None:
    """Validate a single image-quality feature vector."""

    validate_vector(
        quality_features,
        QUALITY_DIM,
        "Quality features",
    )


# --------------------------------------------------
# Record validation
# --------------------------------------------------

def require_fields(
    record: Mapping,
    fields: Iterable[str],
) -> None:
    """Ensure that all required fields are present."""

    missing = set(fields) - set(record)

    if missing:
        raise ContractError(
            f"Missing required fields: {sorted(missing)}"
        )


def validate_metadata(record: Mapping) -> None:
    """Validate metadata shared across all record types."""

    require_fields(
        record,
        (
            "source_id",
            "split",
            "label",
            "corruption_type",
            "family",
            "severity",
        ),
    )

    validate_split(
        record["source_id"],
        record["split"],
    )

    validate_label(record["label"])

    validate_corruption(
        record["corruption_type"],
        record["family"],
        record["severity"],
    )


def validate_dataset_record(record: Mapping) -> None:
    """Validate image data and its metadata."""

    validate_metadata(record)
    require_fields(record, ("image_rgb",))
    validate_image(record["image_rgb"])


def validate_logit_record(record: Mapping) -> None:
    """Validate a cached backbone output."""

    validate_metadata(record)
    require_fields(record, ("model_seed", "logits"))

    seed = record["model_seed"]

    if not is_integer(seed) or seed not in MODEL_SEEDS:
        raise ContractError(f"Invalid model seed: {seed}")

    validate_logits(record["logits"])


def validate_quality_record(record: Mapping) -> None:
    """Validate a cached image-quality record."""

    validate_metadata(record)
    require_fields(record, ("quality_features",))

    validate_quality_features(
        record["quality_features"]
    )


# --------------------------------------------------
# Example keys
# --------------------------------------------------

def example_key(record: Mapping) -> tuple:
    """Return the unique image-condition identifier."""

    validate_metadata(record)

    return (
        record["source_id"],
        record["corruption_type"],
        int(record["severity"]),
    )


def logit_key(record: Mapping) -> tuple:
    """Return the unique seed-specific logit identifier."""

    validate_logit_record(record)

    return example_key(record) + (
        int(record["model_seed"]),
    )


def ensure_unique_keys(
    records: Iterable[Mapping],
    key_fn=example_key,
) -> None:
    """Reject duplicate record identifiers."""

    seen = set()

    for record in records:
        key = key_fn(record)

        if key in seen:
            raise ContractError(
                f"Duplicate record key: {key}"
            )

        seen.add(key)


# --------------------------------------------------
# Cache alignment
# --------------------------------------------------

def align_caches(
    logit_records: Iterable[Mapping],
    quality_records: Iterable[Mapping],
    model_seed: int,
) -> list:
    """Align one backbone's logits with quality features."""

    if (
        not is_integer(model_seed)
        or model_seed not in MODEL_SEEDS
    ):
        raise ContractError(
            f"Invalid model seed: {model_seed}"
        )

    logits_by_key = {}
    quality_by_key = {}

    for record in logit_records:
        validate_logit_record(record)

        if record["model_seed"] != model_seed:
            raise ContractError(
                "Logit cache contains an unexpected model seed."
            )

        key = example_key(record)

        if key in logits_by_key:
            raise ContractError(f"Duplicate logit key: {key}")

        logits_by_key[key] = record

    for record in quality_records:
        validate_quality_record(record)

        key = example_key(record)

        if key in quality_by_key:
            raise ContractError(f"Duplicate quality key: {key}")

        quality_by_key[key] = record

    if not logits_by_key or not quality_by_key:
        raise ContractError("Caches must not be empty.")

    logit_keys = set(logits_by_key)
    quality_keys = set(quality_by_key)

    if logit_keys != quality_keys:
        missing_quality = logit_keys - quality_keys
        missing_logits = quality_keys - logit_keys

        raise ContractError(
            "Cache key mismatch: "
            f"{len(missing_quality)} missing quality records, "
            f"{len(missing_logits)} missing logit records."
        )

    aligned = []

    for key in sorted(logit_keys):
        logit_record = logits_by_key[key]
        quality_record = quality_by_key[key]

        for field in ("label", "split", "family"):
            if logit_record[field] != quality_record[field]:
                raise ContractError(
                    f"Metadata mismatch for {key}: {field}"
                )

        aligned.append({
            **logit_record,
            "quality_features": quality_record[
                "quality_features"
            ],
        })

    return aligned
