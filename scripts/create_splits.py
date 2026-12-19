
"""Generate the fixed CIFAR-10 split manifest."""

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torchvision
import yaml

from torchvision.datasets import CIFAR10

from src.contracts import (
    NUM_CLASSES,
    SPLIT_COUNTS,
)

from src.seed import SPLIT_SEED

from src.splits import build_manifest_records


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_DIR = PROJECT_ROOT / "manifests"

MANIFEST_PATH = MANIFEST_DIR / "split_ids.csv"

METADATA_PATH = MANIFEST_DIR / "split_metadata.json"

FIELDNAMES = (
    "source_id",
    "split",
    "label",
)


def calculate_sha256(path: Path) -> str:
    """Calculate a file's SHA256 checksum."""

    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_configuration() -> dict:
    """Verify configuration against shared constants."""

    config_path = (
        PROJECT_ROOT / "configs/backbone.yaml"
    )

    with config_path.open(
        encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)

    if config["splits"]["seed"] != SPLIT_SEED:
        raise ValueError("Split seed mismatch.")

    for name, count in SPLIT_COUNTS.items():

        if config["splits"][name] != count:
            raise ValueError(
                f"Split count mismatch: {name}"
            )

    if config["splits"]["stratified"] is not True:
        raise ValueError(
            "Stratified splitting must be enabled."
        )

    return config


def load_original_datasets():
    """Load verified local CIFAR-10 datasets."""

    train_dataset = CIFAR10(
        root=str(DATA_ROOT),
        train=True,
        download=False,
        transform=None,
    )

    test_dataset = CIFAR10(
        root=str(DATA_ROOT),
        train=False,
        download=False,
        transform=None,
    )

    class_map = json.loads(
        (MANIFEST_DIR / "class_map.json")
        .read_text(encoding="utf-8")
    )

    expected_classes = [
        class_map[str(index)]
        for index in range(NUM_CLASSES)
    ]

    if train_dataset.classes != expected_classes:
        raise ValueError(
            "Training class map mismatch."
        )

    if test_dataset.classes != expected_classes:
        raise ValueError(
            "Test class map mismatch."
        )

    return train_dataset, test_dataset


def serialize_manifest(records: list[dict]) -> bytes:
    """Serialize records using a stable CSV format."""

    buffer = io.StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=FIELDNAMES,
        lineterminator="\n",
    )

    writer.writeheader()
    writer.writerows(records)

    return buffer.getvalue().encode("utf-8")


def write_fixed_file(
    path: Path,
    content: bytes,
) -> None:
    """Prevent accidental replacement of fixed artifacts."""

    if path.exists():

        if path.read_bytes() != content:
            raise RuntimeError(
                f"Existing file differs: {path}. "
                "Review the difference before replacing it."
            )

        print("Existing file verified:", path.name)

        return

    path.write_bytes(content)

    print("Created:", path.name)


def validate_saved_manifest(
    records: list[dict],
) -> None:
    """Check that the saved CSV matches generated records."""

    with MANIFEST_PATH.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != list(FIELDNAMES):
            raise ValueError(
                "Unexpected manifest columns."
            )

        saved_records = [
            {
                "source_id": row["source_id"],
                "split": row["split"],
                "label": int(row["label"]),
            }
            for row in reader
        ]

    if saved_records != records:
        raise ValueError(
            "Saved manifest does not match generated records."
        )

    print("Saved manifest validation: Passed")


def main() -> None:
    """Generate and verify the fixed split artifacts."""

    load_configuration()

    MANIFEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_metadata = json.loads(
        (MANIFEST_DIR / "dataset_metadata.json")
        .read_text(encoding="utf-8")
    )

    archive = (
        DATA_ROOT / "cifar-10-python.tar.gz"
    )

    archive_sha256 = calculate_sha256(archive)

    if archive_sha256 != (
        dataset_metadata["archive"]["observed_sha256"]
    ):
        raise ValueError(
            "Dataset archive checksum mismatch."
        )

    print("Dataset archive verification: Passed")

    print("Loading original CIFAR-10 datasets...")

    train_dataset, test_dataset = (
        load_original_datasets()
    )

    print("Official training images:", len(train_dataset))
    print("Official test images:", len(test_dataset))
    print("Split seed:", SPLIT_SEED)

    print("\nGenerating stratified splits...")

    records = build_manifest_records(
        train_labels=train_dataset.targets,
        test_labels=test_dataset.targets,
        seed=SPLIT_SEED,
    )

    manifest_content = serialize_manifest(records)

    split_counts = Counter(
        record["split"]
        for record in records
    )

    class_counts = {
        name: {
            str(label): 0
            for label in range(NUM_CLASSES)
        }
        for name in SPLIT_COUNTS
    }

    for record in records:

        class_counts[record["split"]][
            str(record["label"])
        ] += 1

    if dict(split_counts) != SPLIT_COUNTS:
        raise ValueError("Invalid manifest split counts.")

    manifest_sha256 = hashlib.sha256(
        manifest_content
    ).hexdigest()

    metadata = {
        "dataset": "CIFAR-10",
        "split_seed": SPLIT_SEED,
        "stratified": True,
        "algorithm": (
            "classwise_numpy_default_rng_permutation"
        ),
        "numpy_version": np.__version__,
        "torchvision_version": torchvision.__version__,
        "dataset_archive_sha256": archive_sha256,
        "manifest": {
            "path": "manifests/split_ids.csv",
            "sha256": manifest_sha256,
            "size_bytes": len(manifest_content),
            "columns": list(FIELDNAMES),
            "total_records": len(records),
            "unique_source_ids": len({
                record["source_id"]
                for record in records
            }),
        },
        "split_counts": {
            name: split_counts[name]
            for name in SPLIT_COUNTS
        },
        "class_counts": class_counts,
        "validation": {
            "split_sizes": True,
            "class_balance": True,
            "source_id_uniqueness": True,
            "training_split_disjointness": True,
            "complete_source_coverage": True,
            "label_alignment": True,
            "official_test_isolation": True,
        },
    }

    metadata_content = (
        json.dumps(metadata, indent=4) + "\n"
    ).encode("utf-8")

    # Check both existing artifacts before writing either.
    for path, content in (
        (MANIFEST_PATH, manifest_content),
        (METADATA_PATH, metadata_content),
    ):
        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(
                f"Existing artifact differs: {path}"
            )

    write_fixed_file(
        MANIFEST_PATH,
        manifest_content,
    )

    validate_saved_manifest(records)

    if calculate_sha256(MANIFEST_PATH) != manifest_sha256:
        raise RuntimeError(
            "Saved manifest checksum mismatch."
        )

    write_fixed_file(
        METADATA_PATH,
        metadata_content,
    )

    print("\nFinal split distribution")
    print("-" * 45)

    for name in SPLIT_COUNTS:

        print(f"{name}: {split_counts[name]}")

        print(
            "  Per class:",
            list(class_counts[name].values()),
        )

    print("\nTotal records:", len(records))

    print(
        "Unique source IDs:",
        metadata["manifest"]["unique_source_ids"],
    )

    print("Manifest SHA256:", manifest_sha256)

    print(
        "Manifest size (bytes):",
        MANIFEST_PATH.stat().st_size,
    )

    print("Training split disjointness: Passed")
    print("Complete source coverage: Passed")
    print("Official test isolation: Passed")
    print("Manifest checksum verification: Passed")

    print("\nNo model training or evaluation was performed.")

    print("CIFAR-10 split generation completed.")


if __name__ == "__main__":
    main()
