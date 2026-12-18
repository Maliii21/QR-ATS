
"""Compute CIFAR-10 normalization using classifier_train only."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from src.contracts import (
    SPLIT_COUNTS,
    validate_source_id,
    validate_split,
    validate_label,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_DIR = PROJECT_ROOT / "manifests"

MANIFEST_PATH = MANIFEST_DIR / "split_ids.csv"

OUTPUT_PATH = MANIFEST_DIR / "normalization.json"

SOURCE_SPLIT = "classifier_train"

CHUNK_SIZE = 512


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA256 checksum."""

    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_training_records() -> list[dict]:
    """Read classifier training assignments only."""

    metadata = json.loads(
        (MANIFEST_DIR / "split_metadata.json")
        .read_text(encoding="utf-8")
    )

    manifest_hash = sha256_file(MANIFEST_PATH)

    if manifest_hash != metadata["manifest"]["sha256"]:
        raise ValueError(
            "Split manifest checksum mismatch."
        )

    records = []

    with MANIFEST_PATH.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != [
            "source_id",
            "split",
            "label",
        ]:
            raise ValueError(
                "Unexpected manifest columns."
            )

        for row in reader:

            if row["split"] != SOURCE_SPLIT:
                continue

            source_id = row["source_id"]
            label = int(row["label"])

            validate_source_id(source_id)

            validate_split(
                source_id,
                SOURCE_SPLIT,
            )

            validate_label(label)

            records.append({
                "source_id": source_id,
                "label": label,
            })

    expected_count = SPLIT_COUNTS[SOURCE_SPLIT]

    if len(records) != expected_count:
        raise ValueError(
            "Unexpected classifier training count."
        )

    source_ids = {
        record["source_id"]
        for record in records
    }

    if len(source_ids) != len(records):
        raise ValueError(
            "Duplicate training source IDs."
        )

    return records


def compute_channel_statistics(
    images: np.ndarray,
    indices: np.ndarray,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute population RGB mean and standard deviation."""

    if images.ndim != 4 or images.shape[1:] != (
        32, 32, 3
    ):
        raise ValueError(
            "Unexpected CIFAR-10 image shape."
        )

    if images.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 RGB images."
        )

    if indices.ndim != 1 or indices.size == 0:
        raise ValueError(
            "Expected non-empty one-dimensional indices."
        )

    if not np.issubdtype(
        indices.dtype, np.integer
    ):
        raise ValueError(
            "Image indices must be integers."
        )

    if np.any(indices < 0) or np.any(
        indices >= len(images)
    ):
        raise ValueError(
            "Image index out of range."
        )

    if len(np.unique(indices)) != len(indices):
        raise ValueError(
            "Duplicate image indices."
        )

    if chunk_size <= 0:
        raise ValueError(
            "Chunk size must be positive."
        )

    channel_sum = np.zeros(
        3, dtype=np.float64
    )

    channel_squared_sum = np.zeros(
        3, dtype=np.float64
    )

    pixel_count = 0

    for start in range(
        0, len(indices), chunk_size
    ):

        batch_indices = indices[
            start:start + chunk_size
        ]

        batch = images[
            batch_indices
        ].astype(np.float64)

        batch /= 255.0

        channel_sum += batch.sum(
            axis=(0, 1, 2)
        )

        channel_squared_sum += (
            batch ** 2
        ).sum(axis=(0, 1, 2))

        pixel_count += (
            batch.shape[0]
            * batch.shape[1]
            * batch.shape[2]
        )

    mean = channel_sum / pixel_count

    variance = (
        channel_squared_sum / pixel_count
        - mean ** 2
    )

    variance = np.maximum(
        variance, 0.0
    )

    std = np.sqrt(variance)

    if not np.all(np.isfinite(mean)):
        raise ValueError(
            "Non-finite channel means."
        )

    if not np.all(np.isfinite(std)):
        raise ValueError(
            "Non-finite channel standard deviations."
        )

    if np.any(mean < 0) or np.any(mean > 1):
        raise ValueError(
            "Channel means out of range."
        )

    if np.any(std <= 0):
        raise ValueError(
            "Channel standard deviations must be positive."
        )

    return mean, std, pixel_count


def main() -> None:

    print("Loading fixed training assignments...")

    records = load_training_records()

    print("Source split:", SOURCE_SPLIT)

    print("Selected images:", len(records))

    # Only the official training dataset is loaded.
    # The official test dataset is not instantiated.
    dataset = CIFAR10(
        root=str(DATA_ROOT),
        train=True,
        download=False,
        transform=None,
    )

    if len(dataset) != 50000:
        raise ValueError(
            "Unexpected original training dataset size."
        )

    indices = np.asarray(
        [
            int(record["source_id"].split(":")[1])
            for record in records
        ],
        dtype=np.int64,
    )

    for index, record in zip(indices, records):

        if int(dataset.targets[index]) != record["label"]:
            raise ValueError(
                f"Label mismatch: {record['source_id']}"
            )

    print("Training label alignment: Passed")

    print("\nComputing RGB statistics...")

    mean, std, pixel_count = (
        compute_channel_statistics(
            dataset.data,
            indices,
        )
    )

    expected_pixels = len(records) * 32 * 32

    if pixel_count != expected_pixels:
        raise RuntimeError(
            "Unexpected pixel count."
        )

    metadata = {
        "dataset": "CIFAR-10",
        "source_split": SOURCE_SPLIT,
        "num_images": len(records),
        "pixels_per_channel": pixel_count,
        "channel_order": ["R", "G", "B"],
        "input_range": [0.0, 1.0],
        "raw_dtype": "uint8",
        "accumulation_dtype": "float64",
        "model_input_dtype": "float32",
        "standard_deviation": "population",
        "augmentation_applied": False,
        "chunk_size": CHUNK_SIZE,
        "numpy_version": np.__version__,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "split_manifest_sha256": sha256_file(
            MANIFEST_PATH
        ),
    }

    content = (
        json.dumps(metadata, indent=4) + "\n"
    ).encode("utf-8")

    if OUTPUT_PATH.exists():

        if OUTPUT_PATH.read_bytes() != content:
            raise RuntimeError(
                "Existing normalization metadata differs. "
                "Review before replacing."
            )

        print("Existing normalization metadata verified.")

    else:

        OUTPUT_PATH.write_bytes(content)

        print("Created:", OUTPUT_PATH.name)

    print("\nNormalization statistics")
    print("-" * 40)

    for channel, mu, sigma in zip(
        ("R", "G", "B"),
        mean,
        std,
    ):

        print(
            f"{channel}: "
            f"mean={mu:.10f}, "
            f"std={sigma:.10f}"
        )

    print("\nImages used:", len(records))
    print("Pixels per channel:", pixel_count)
    print("Source split:", SOURCE_SPLIT)

    print("Augmentation applied: False")
    print("Official test dataset loaded: False")

    print(
        "Normalization SHA256:",
        sha256_file(OUTPUT_PATH),
    )

    print("\nNormalization computation completed.")


if __name__ == "__main__":
    main()
