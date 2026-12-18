
"""Shared data loading utilities for QR-ATS."""

import torch
import yaml

from torchvision import transforms

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from numbers import Integral

from torch.utils.data import (
    Dataset,
    DataLoader,
)
from torchvision.datasets import CIFAR10

import numpy as np

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
    IMAGE_SHAPE,
    validate_source_id,
    validate_split,
    validate_label,
    validate_dataset_record,
    validate_image,
    validate_metadata,
)
from src.seed import (
    MODEL_SEEDS,
    make_generator,
    seed_worker,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_DIR = PROJECT_ROOT / "manifests"

DEFAULT_MANIFEST_PATH = (
    MANIFEST_DIR / "split_ids.csv"
)

DEFAULT_SPLIT_METADATA_PATH = (
    MANIFEST_DIR / "split_metadata.json"
)

DEFAULT_NORMALIZATION_PATH = (
    MANIFEST_DIR / "normalization.json"
)

MANIFEST_COLUMNS = [
    "source_id",
    "split",
    "label",
]


# ==================================================
# File integrity
# ==================================================

def sha256_file(path: str | Path) -> str:
    """Calculate the SHA256 checksum of a file."""

    path = Path(path)

    with path.open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


# ==================================================
# Manifest loading
# ==================================================

def load_split_manifest(
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    metadata_path: str | Path = DEFAULT_SPLIT_METADATA_PATH,
) -> list[dict]:
    """Load and validate the canonical split manifest."""

    manifest_path = Path(manifest_path)

    metadata_path = Path(metadata_path)

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    actual_hash = sha256_file(
        manifest_path
    )

    expected_hash = metadata[
        "manifest"
    ]["sha256"]

    if actual_hash != expected_hash:
        raise ValueError(
            "Split manifest checksum mismatch."
        )

    if manifest_path.stat().st_size != (
        metadata["manifest"]["size_bytes"]
    ):
        raise ValueError(
            "Split manifest file size mismatch."
        )

    if metadata["split_counts"] != SPLIT_COUNTS:
        raise ValueError(
            "Split metadata count mismatch."
        )

    records = []

    seen_ids = set()

    split_counts = Counter()

    class_counts = {
        name: Counter()
        for name in SPLIT_COUNTS
    }

    with manifest_path.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != MANIFEST_COLUMNS:
            raise ValueError(
                "Unexpected manifest columns."
            )

        for row in reader:

            if set(row) != set(MANIFEST_COLUMNS):
                raise ValueError(
                    "Invalid manifest row structure."
                )

            if any(
                value is None
                for value in row.values()
            ):
                raise ValueError(
                    "Missing manifest field."
                )

            source_id = row["source_id"]

            split = row["split"]

            label = int(row["label"])

            validate_source_id(source_id)

            validate_split(
                source_id,
                split,
            )

            validate_label(label)

            if source_id in seen_ids:
                raise ValueError(
                    f"Duplicate source ID: {source_id}"
                )

            seen_ids.add(source_id)

            records.append({
                "source_id": source_id,
                "split": split,
                "label": label,
            })

            split_counts[split] += 1

            class_counts[split][label] += 1

    expected_total = sum(
        SPLIT_COUNTS.values()
    )

    if len(records) != expected_total:
        raise ValueError(
            "Unexpected manifest record count."
        )

    if len(records) != (
        metadata["manifest"]["total_records"]
    ):
        raise ValueError(
            "Manifest metadata record count mismatch."
        )

    if len(seen_ids) != (
        metadata["manifest"]["unique_source_ids"]
    ):
        raise ValueError(
            "Manifest metadata unique ID mismatch."
        )

    if dict(split_counts) != SPLIT_COUNTS:
        raise ValueError(
            "Unexpected split distribution."
        )

    for split, count in SPLIT_COUNTS.items():

        expected_per_class = (
            count // NUM_CLASSES
        )

        expected_distribution = {
            label: expected_per_class
            for label in range(NUM_CLASSES)
        }

        if dict(class_counts[split]) != (
            expected_distribution
        ):
            raise ValueError(
                f"Class imbalance: {split}"
            )

    expected_ids = {
        f"train:{index:05d}"
        for index in range(50000)
    }

    expected_ids.update({
        f"test:{index:05d}"
        for index in range(10000)
    })

    if seen_ids != expected_ids:
        raise ValueError(
            "Incomplete source ID coverage."
        )

    return records


# ==================================================
# Split selection
# ==================================================

def get_split_records(
    records: list[dict],
    split: str,
    *,
    allow_test: bool = False,
) -> list[dict]:
    """Select records belonging to one authorized split."""

    if split not in SPLIT_COUNTS:
        raise ValueError(
            f"Unknown split: {split}"
        )

    if split == "test" and not allow_test:
        raise PermissionError(
            "Official test access is disabled."
        )

    selected = [
        record.copy()
        for record in records
        if record["split"] == split
    ]

    expected_count = SPLIT_COUNTS[split]

    if len(selected) != expected_count:
        raise ValueError(
            f"Unexpected record count for {split}."
        )

    seen_ids = set()

    for record in selected:

        source_id = record["source_id"]

        validate_source_id(source_id)

        validate_split(
            source_id,
            split,
        )

        validate_label(
            record["label"]
        )

        if source_id in seen_ids:
            raise ValueError(
                f"Duplicate source ID: {source_id}"
            )

        seen_ids.add(source_id)

    return selected


# ==================================================
# Normalization loading
# ==================================================

def load_normalization(
    normalization_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Load verified training-only RGB statistics."""

    normalization_path = Path(
        normalization_path
    )

    metadata = json.loads(
        normalization_path.read_text(
            encoding="utf-8"
        )
    )

    if metadata["dataset"] != "CIFAR-10":
        raise ValueError(
            "Unexpected normalization dataset."
        )

    if metadata["source_split"] != "classifier_train":
        raise ValueError(
            "Normalization must use classifier_train only."
        )

    expected_images = SPLIT_COUNTS[
        "classifier_train"
    ]

    if metadata["num_images"] != expected_images:
        raise ValueError(
            "Invalid normalization image count."
        )

    if metadata["pixels_per_channel"] != (
        expected_images * 32 * 32
    ):
        raise ValueError(
            "Invalid normalization pixel count."
        )

    if metadata["channel_order"] != [
        "R", "G", "B"
    ]:
        raise ValueError(
            "Invalid normalization channel order."
        )

    if metadata["input_range"] != [0.0, 1.0]:
        raise ValueError(
            "Invalid normalization input range."
        )

    if metadata["augmentation_applied"] is not False:
        raise ValueError(
            "Normalization statistics must use raw images."
        )

    if metadata["standard_deviation"] != "population":
        raise ValueError(
            "Expected population standard deviation."
        )

    if metadata["raw_dtype"] != "uint8":
        raise ValueError(
            "Unexpected raw image dtype."
        )

    if metadata["accumulation_dtype"] != "float64":
        raise ValueError(
            "Unexpected accumulation dtype."
        )

    if metadata["model_input_dtype"] != "float32":
        raise ValueError(
            "Unexpected model input dtype."
        )

    actual_manifest_hash = sha256_file(
        manifest_path
    )

    if metadata["split_manifest_sha256"] != (
        actual_manifest_hash
    ):
        raise ValueError(
            "Normalization manifest checksum mismatch."
        )

    mean = np.asarray(
        metadata["mean"],
        dtype=np.float64,
    )

    std = np.asarray(
        metadata["std"],
        dtype=np.float64,
    )

    if mean.shape != (3,) or std.shape != (3,):
        raise ValueError(
            "Expected three RGB normalization values."
        )

    if not np.all(np.isfinite(mean)):
        raise ValueError(
            "Non-finite normalization means."
        )

    if not np.all(np.isfinite(std)):
        raise ValueError(
            "Non-finite normalization standard deviations."
        )

    if np.any(mean < 0) or np.any(mean > 1):
        raise ValueError(
            "Normalization means out of range."
        )

    if np.any(std <= 0) or np.any(std > 0.5):
        raise ValueError(
            "Invalid normalization standard deviations."
        )

    return (
        tuple(float(value) for value in mean),
        tuple(float(value) for value in std),
    )


# ==================================================
# Raw CIFAR-10 Dataset
# ==================================================

class RawCIFAR10Dataset(Dataset):
    """Manifest-backed clean CIFAR-10 dataset.

    Returns original RGB images and validated metadata.

    No augmentation, normalization, or corruption
    is applied by this dataset.

    Official test images remain disabled until the
    final evaluation access mechanism is implemented.
    """

    def __init__(
        self,
        split: str,
        root: str | Path = DATA_ROOT,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        metadata_path: str | Path = DEFAULT_SPLIT_METADATA_PATH,
    ) -> None:

        super().__init__()

        # Reject invalid splits before loading images.
        if split not in SPLIT_COUNTS:
            raise ValueError(
                f"Unknown split: {split}"
            )

        # Final test image access is not implemented yet.
        if split == "test":
            raise PermissionError(
                "Official test image access requires "
                "the final protocol lock mechanism."
            )

        self.split = split

        self.root = Path(root)

        # Load the canonical source assignments.
        manifest_records = load_split_manifest(
            manifest_path=manifest_path,
            metadata_path=metadata_path,
        )

        selected_records = get_split_records(
            manifest_records,
            split,
        )

        # Keep only the selected split metadata.
        self._records = tuple(
            selected_records
        )

        # All currently authorized splits originate
        # from the official training dataset.
        self._dataset = CIFAR10(
            root=str(self.root),
            train=True,
            download=False,
            transform=None,
            target_transform=None,
        )

        self._validate_original_dataset()

        self._indices = tuple(
            int(record["source_id"].split(":")[1])
            for record in self._records
        )

        self._validate_label_alignment()

    def _validate_original_dataset(self) -> None:
        """Validate the original CIFAR-10 dataset."""

        if len(self._dataset) != 50000:
            raise ValueError(
                "Unexpected original training dataset size."
            )

        images = self._dataset.data

        if not isinstance(images, np.ndarray):
            raise ValueError(
                "Expected a NumPy image array."
            )

        expected_shape = (
            50000,
            *IMAGE_SHAPE,
        )

        if images.shape != expected_shape:
            raise ValueError(
                f"Unexpected dataset shape: {images.shape}"
            )

        if images.dtype != np.uint8:
            raise ValueError(
                "Expected uint8 RGB images."
            )

        if len(self._dataset.targets) != 50000:
            raise ValueError(
                "Unexpected number of original labels."
            )

        class_map_path = (
            MANIFEST_DIR / "class_map.json"
        )

        class_map = json.loads(
            class_map_path.read_text(
                encoding="utf-8"
            )
        )

        expected_classes = [
            class_map[str(index)]
            for index in range(NUM_CLASSES)
        ]

        if self._dataset.classes != expected_classes:
            raise ValueError(
                "Original dataset class map mismatch."
            )

    def _validate_label_alignment(self) -> None:
        """Verify selected labels against original targets."""

        if len(self._indices) != len(self._records):
            raise ValueError(
                "Source index count mismatch."
            )

        if len(set(self._indices)) != len(self._indices):
            raise ValueError(
                "Duplicate source indices."
            )

        for source_index, record in zip(
            self._indices,
            self._records,
        ):

            if not 0 <= source_index < len(self._dataset):
                raise ValueError(
                    "Original source index out of range."
                )

            original_label = int(
                self._dataset.targets[source_index]
            )

            if original_label != record["label"]:
                raise ValueError(
                    f"Label mismatch: {record['source_id']}"
                )

    def __len__(self) -> int:
        """Return the number of selected images."""

        return len(self._records)

    def __getitem__(self, index: int) -> dict:
        """Return one validated clean image record."""

        if isinstance(index, (bool, np.bool_)):
            raise TypeError(
                "Dataset index must be an integer."
            )

        if not isinstance(index, Integral):
            raise TypeError(
                "Dataset index must be an integer."
            )

        index = int(index)

        if not 0 <= index < len(self):
            raise IndexError(
                "Dataset index out of range."
            )

        metadata = self._records[index]

        source_index = self._indices[index]

        # Return an independent, contiguous RGB image.
        image_rgb = self._dataset.data[
            source_index
        ].copy(order="C")

        record = {
        "source_id": metadata["source_id"],
        "split": metadata["split"],
        "label": metadata["label"],
        "corruption_type": "clean",
        "family": "clean",
        "severity": 0,
        "image_rgb": image_rgb,
    }

        validate_dataset_record(record)

        return record

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Return the selected source identifiers."""

        return tuple(
            record["source_id"]
            for record in self._records
        )


# ==================================================
# Model preprocessing configuration
# ==================================================

DEFAULT_BACKBONE_CONFIG_PATH = (
    PROJECT_ROOT / "configs" / "backbone.yaml"
)


def load_preprocessing_config(
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> dict:
    """Load and validate the backbone preprocessing policy."""

    config_path = Path(config_path)

    with config_path.open(
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    preprocessing = config["preprocessing"]

    if preprocessing["normalization"] != "train_only":
        raise ValueError(
            "Normalization must use classifier_train only."
        )

    if preprocessing["augmentation_scope"] != (
        "classifier_train"
    ):
        raise ValueError(
            "Augmentation must be restricted to classifier_train."
        )

    if config["dataset"]["image_size"] != 32:
        raise ValueError(
            "Expected CIFAR-10 image size of 32."
        )

    if config["dataset"]["channels"] != 3:
        raise ValueError(
            "Expected three RGB channels."
        )

    crop = preprocessing["random_crop"]

    flip = preprocessing["horizontal_flip"]

    if not isinstance(crop["enabled"], bool):
        raise ValueError(
            "Invalid random crop configuration."
        )

    if not isinstance(flip["enabled"], bool):
        raise ValueError(
            "Invalid horizontal flip configuration."
        )

    if crop["size"] != 32:
        raise ValueError(
            "Random crop output must be 32x32."
        )

    padding = crop["padding"]

    if (
        isinstance(padding, bool)
        or not isinstance(padding, int)
        or padding < 0
    ):
        raise ValueError(
            "Invalid random crop padding."
        )

    probability = flip["probability"]

    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not 0.0 <= probability <= 1.0
    ):
        raise ValueError(
            "Invalid horizontal flip probability."
        )

    return {
        "normalization": "train_only",
        "augmentation_scope": "classifier_train",
        "random_crop": {
            "enabled": crop["enabled"],
            "size": crop["size"],
            "padding": padding,
        },
        "horizontal_flip": {
            "enabled": flip["enabled"],
            "probability": float(probability),
        },
    }


# ==================================================
# Transform construction
# ==================================================

def build_transform(
    split: str,
    *,
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
    normalization_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> transforms.Compose:
    """Build the preprocessing pipeline for one split."""

    if split not in SPLIT_COUNTS:
        raise ValueError(
            f"Unknown split: {split}"
        )

    if split == "test":
        raise PermissionError(
            "Official test preprocessing requires "
            "the final protocol lock mechanism."
        )

    preprocessing = load_preprocessing_config(
        config_path
    )

    mean, std = load_normalization(
        normalization_path=normalization_path,
        manifest_path=manifest_path,
    )

    operations = [
        transforms.ToPILImage(),
    ]

    # Random augmentation is restricted to
    # classifier training images.
    if split == "classifier_train":

        crop = preprocessing["random_crop"]

        flip = preprocessing["horizontal_flip"]

        if crop["enabled"]:

            operations.append(
                transforms.RandomCrop(
                    size=crop["size"],
                    padding=crop["padding"],
                    fill=0,
                    padding_mode="constant",
                )
            )

        if flip["enabled"]:

            operations.append(
                transforms.RandomHorizontalFlip(
                    p=flip["probability"],
                )
            )

    operations.extend([
        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std,
        ),
    ])

    return transforms.Compose(operations)


# ==================================================
# Model input validation
# ==================================================

def validate_model_input(
    image: torch.Tensor,
) -> None:
    """Validate a single model-ready image tensor."""

    if not isinstance(image, torch.Tensor):
        raise TypeError(
            "Model input must be a PyTorch tensor."
        )

    if image.shape != (3, 32, 32):
        raise ValueError(
            f"Unexpected model input shape: {image.shape}"
        )

    if image.dtype != torch.float32:
        raise ValueError(
            "Model input must have float32 dtype."
        )

    if not torch.isfinite(image).all().item():
        raise ValueError(
            "Model input contains non-finite values."
        )


# ==================================================
# Apply preprocessing
# ==================================================

def transform_image(
    image_rgb: np.ndarray,
    transform: transforms.Compose,
) -> torch.Tensor:
    """Convert a raw RGB image into a model-ready tensor."""

    validate_image(image_rgb)

    # Protect the original image from modification.
    image_copy = image_rgb.copy(order="C")

    image_tensor = transform(image_copy)

    image_tensor = image_tensor.contiguous()

    validate_model_input(image_tensor)

    return image_tensor


# ==================================================
# Model-ready record validation
# ==================================================

MODEL_RECORD_FIELDS = frozenset({
    "source_id",
    "split",
    "label",
    "corruption_type",
    "family",
    "severity",
    "image",
})


def validate_model_record(record: dict) -> None:
    """Validate a model-ready image and its metadata."""

    if not isinstance(record, dict):

        raise TypeError(
            "Model record must be a dictionary."
        )

    if set(record) != MODEL_RECORD_FIELDS:

        missing = MODEL_RECORD_FIELDS - set(record)

        unexpected = set(record) - MODEL_RECORD_FIELDS

        raise ValueError(
            "Invalid model record fields. "
            f"Missing: {sorted(missing)}. "
            f"Unexpected: {sorted(unexpected)}."
        )

    validate_metadata(record)

    validate_model_input(record["image"])

    if not record["image"].is_contiguous():

        raise ValueError(
            "Model input must be contiguous."
        )


# ==================================================
# Model-ready CIFAR-10 Dataset
# ==================================================

class ModelReadyCIFAR10Dataset(Dataset):
    """Manifest-backed CIFAR-10 dataset for model input.

    Combines the raw dataset with split-specific
    preprocessing while preserving source metadata.

    Returns normalized float32 CHW tensors.

    Official test access remains disabled until
    the final protocol lock mechanism is implemented.
    """

    def __init__(
        self,
        split: str,
        root: str | Path = DATA_ROOT,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        metadata_path: str | Path = DEFAULT_SPLIT_METADATA_PATH,
        config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
        normalization_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    ) -> None:

        super().__init__()

        if split not in SPLIT_COUNTS:

            raise ValueError(
                f"Unknown split: {split}"
            )

        if split == "test":

            raise PermissionError(
                "Official test access requires "
                "the final protocol lock mechanism."
            )

        self.split = split

        # Validate preprocessing before loading images.
        self._transform = build_transform(
            split=split,
            config_path=config_path,
            normalization_path=normalization_path,
            manifest_path=manifest_path,
        )

        # Reuse the validated raw dataset.
        self._raw_dataset = RawCIFAR10Dataset(
            split=split,
            root=root,
            manifest_path=manifest_path,
            metadata_path=metadata_path,
        )

    def __len__(self) -> int:
        """Return the number of selected examples."""

        return len(self._raw_dataset)

    def __getitem__(self, index: int) -> dict:
        """Return a model-ready record."""

        raw_record = self._raw_dataset[index]

        validate_dataset_record(raw_record)

        if raw_record["split"] != self.split:

            raise ValueError(
                "Raw record split does not match "
                "the model-ready dataset split."
            )

        image_tensor = transform_image(
            raw_record["image_rgb"],
            self._transform,
        )

        record = {
            "source_id": raw_record["source_id"],
            "split": raw_record["split"],
            "label": raw_record["label"],
            "corruption_type": raw_record["corruption_type"],
            "family": raw_record["family"],
            "severity": raw_record["severity"],
            "image": image_tensor,
        }

        validate_model_record(record)

        return record

    @property
    def source_ids(self) -> tuple[str, ...]:
        """Return the selected source identifiers."""

        return self._raw_dataset.source_ids


# ==================================================
# DataLoader configuration
# ==================================================

def load_dataloader_config(
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
) -> dict:
    """Load and validate DataLoader settings."""

    config_path = Path(config_path)

    with config_path.open(
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    train_batch_size = config["training"]["batch_size"]

    evaluation_batch_size = config[
        "evaluation"
    ]["batch_size"]

    num_workers = config["runtime"]["num_workers"]

    for name, value in (
        ("training.batch_size", train_batch_size),
        ("evaluation.batch_size", evaluation_batch_size),
    ):

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):

            raise ValueError(
                f"Invalid {name}: {value}"
            )

    if (
        isinstance(num_workers, bool)
        or not isinstance(num_workers, int)
        or num_workers < 0
    ):

        raise ValueError(
            "num_workers must be a non-negative integer."
        )

    seeds = config["training"]["seeds"]

    if (
        not isinstance(seeds, list)
        or any(
            isinstance(seed, bool)
            or not isinstance(seed, int)
            for seed in seeds
        )
        or tuple(seeds) != MODEL_SEEDS
    ):

        raise ValueError(
            "Training seeds do not match "
            "the shared experimental contract."
        )

    return {
        "train_batch_size": train_batch_size,
        "evaluation_batch_size": evaluation_batch_size,
        "num_workers": num_workers,
        "model_seeds": tuple(seeds),
    }


# ==================================================
# Model batch validation
# ==================================================

def validate_model_batch(
    batch: dict,
    expected_split: str,
) -> None:
    """Validate a collated batch of model-ready records."""

    if expected_split not in SPLIT_COUNTS:

        raise ValueError(
            f"Unknown split: {expected_split}"
        )

    if expected_split == "test":

        raise PermissionError(
            "Official test access remains disabled."
        )

    if not isinstance(batch, dict):

        raise TypeError(
            "Model batch must be a dictionary."
        )

    if set(batch) != MODEL_RECORD_FIELDS:

        raise ValueError(
            "Invalid model batch fields."
        )

    images = batch["image"]

    if not isinstance(images, torch.Tensor):

        raise TypeError(
            "Batch images must be a tensor."
        )

    if (
        images.ndim != 4
        or tuple(images.shape[1:]) != (3, 32, 32)
        or images.shape[0] == 0
    ):

        raise ValueError(
            f"Invalid batch image shape: {images.shape}"
        )

    if images.dtype != torch.float32:

        raise ValueError(
            "Batch images must have float32 dtype."
        )

    if not images.is_contiguous():

        raise ValueError(
            "Batch images must be contiguous."
        )

    if not torch.isfinite(images).all().item():

        raise ValueError(
            "Batch images contain non-finite values."
        )

    batch_size = images.shape[0]

    for field in ("label", "severity"):

        values = batch[field]

        if not isinstance(values, torch.Tensor):

            raise TypeError(
                f"{field} must be a tensor."
            )

        if values.dtype != torch.int64:

            raise ValueError(
                f"{field} must have int64 dtype."
            )

        if values.shape != (batch_size,):

            raise ValueError(
                f"Invalid {field} batch shape."
            )

    for field in (
        "source_id",
        "split",
        "corruption_type",
        "family",
    ):

        values = batch[field]

        if not isinstance(values, (list, tuple)):

            raise TypeError(
                f"{field} must be a sequence."
            )

        if len(values) != batch_size:

            raise ValueError(
                f"Invalid {field} batch length."
            )

        if not all(
            isinstance(value, str)
            for value in values
        ):

            raise TypeError(
                f"{field} must contain strings."
            )

    labels = batch["label"].tolist()

    severities = batch["severity"].tolist()

    seen_ids = set()

    for index in range(batch_size):

        metadata = {
            "source_id": batch["source_id"][index],
            "split": batch["split"][index],
            "label": labels[index],
            "corruption_type": (
                batch["corruption_type"][index]
            ),
            "family": batch["family"][index],
            "severity": severities[index],
        }

        validate_metadata(metadata)

        if metadata["split"] != expected_split:

            raise ValueError(
                "Batch contains an unexpected split."
            )

        if (
            metadata["corruption_type"] != "clean"
            or metadata["family"] != "clean"
            or metadata["severity"] != 0
        ):

            raise ValueError(
                "Expected clean CIFAR-10 records."
            )

        source_id = metadata["source_id"]

        if source_id in seen_ids:

            raise ValueError(
                f"Duplicate source ID in batch: {source_id}"
            )

        seen_ids.add(source_id)


# ==================================================
# Reproducible DataLoader construction
# ==================================================

def build_dataloader(
    split: str,
    seed: int,
    *,
    root: str | Path = DATA_ROOT,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    metadata_path: str | Path = DEFAULT_SPLIT_METADATA_PATH,
    config_path: str | Path = DEFAULT_BACKBONE_CONFIG_PATH,
    normalization_path: str | Path = DEFAULT_NORMALIZATION_PATH,
    pin_memory: bool = False,
) -> DataLoader:
    """Build a reproducible clean CIFAR-10 DataLoader.

    Training:
        - Random augmentation
        - Shuffled source order

    Evaluation:
        - Deterministic preprocessing
        - Fixed manifest order

    All splits:
        - Preserve source metadata
        - Keep the final incomplete batch
        - Use a dedicated seeded generator

    Official test access remains disabled.
    """

    if split not in SPLIT_COUNTS:

        raise ValueError(
            f"Unknown split: {split}"
        )

    if split == "test":

        raise PermissionError(
            "Official test access requires "
            "the final protocol lock mechanism."
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed not in MODEL_SEEDS
    ):

        raise ValueError(
            f"Seed must be one of {MODEL_SEEDS}."
        )

    if not isinstance(pin_memory, bool):

        raise TypeError(
            "pin_memory must be a boolean."
        )

    settings = load_dataloader_config(
        config_path
    )

    dataset = ModelReadyCIFAR10Dataset(
        split=split,
        root=root,
        manifest_path=manifest_path,
        metadata_path=metadata_path,
        config_path=config_path,
        normalization_path=normalization_path,
    )

    is_training = (
        split == "classifier_train"
    )

    batch_size = (
        settings["train_batch_size"]
        if is_training
        else settings["evaluation_batch_size"]
    )

    generator = make_generator(seed)

    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=is_training,
        num_workers=settings["num_workers"],
        drop_last=False,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=False,
    )

    return loader
