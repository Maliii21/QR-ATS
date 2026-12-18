
"""Independently validate the saved CIFAR-10 split manifest."""

import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml
from torchvision.datasets import CIFAR10


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_DIR = PROJECT_ROOT / "manifests"

MANIFEST_PATH = MANIFEST_DIR / "split_ids.csv"

METADATA_PATH = MANIFEST_DIR / "split_metadata.json"

TRAIN_SPLITS = (
    "classifier_train",
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

EXPECTED_COUNTS = {
    "classifier_train": 40000,
    "classifier_val": 5000,
    "calibrator_fit": 4000,
    "calibrator_dev": 1000,
    "test": 10000,
}

EXPECTED_COLUMNS = [
    "source_id",
    "split",
    "label",
]


def require(condition, message):
    """Raise an error when validation fails."""

    if not condition:
        raise ValueError(message)


def sha256_file(path):
    """Calculate SHA256 for an existing file."""

    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def main():

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    dataset_metadata = json.loads(
        (MANIFEST_DIR / "dataset_metadata.json")
        .read_text(encoding="utf-8")
    )

    with (
        PROJECT_ROOT / "configs/backbone.yaml"
    ).open(encoding="utf-8") as file:

        config = yaml.safe_load(file)

    # 1. Verify configuration and metadata

    require(
        metadata["split_seed"]
        == config["splits"]["seed"]
        == 2026,
        "Split seed mismatch.",
    )

    require(
        metadata["stratified"] is True
        and config["splits"]["stratified"] is True,
        "Stratification configuration mismatch.",
    )

    for split, count in EXPECTED_COUNTS.items():

        require(
            config["splits"][split] == count,
            f"Configuration count mismatch: {split}",
        )

    require(
        metadata["split_counts"] == EXPECTED_COUNTS,
        "Metadata split counts mismatch.",
    )

    print("Configuration verification: Passed")

    # 2. Verify dataset provenance

    archive = (
        DATA_ROOT / "cifar-10-python.tar.gz"
    )

    archive_hash = sha256_file(archive)

    require(
        archive_hash
        == metadata["dataset_archive_sha256"]
        == dataset_metadata["archive"]["observed_sha256"],
        "Dataset archive checksum mismatch.",
    )

    print("Dataset provenance verification: Passed")

    # 3. Verify manifest file integrity

    manifest_hash = sha256_file(MANIFEST_PATH)

    require(
        manifest_hash
        == metadata["manifest"]["sha256"],
        "Manifest checksum mismatch.",
    )

    require(
        MANIFEST_PATH.stat().st_size
        == metadata["manifest"]["size_bytes"],
        "Manifest file size mismatch.",
    )

    print("Manifest checksum verification: Passed")

    # 4. Load original datasets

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

    require(
        len(train_dataset) == 50000,
        "Invalid original training dataset size.",
    )

    require(
        len(test_dataset) == 10000,
        "Invalid original test dataset size.",
    )

    class_map = json.loads(
        (MANIFEST_DIR / "class_map.json")
        .read_text(encoding="utf-8")
    )

    expected_classes = [
        class_map[str(index)]
        for index in range(10)
    ]

    require(
        train_dataset.classes
        == test_dataset.classes
        == expected_classes,
        "Class map mismatch.",
    )

    print("Original dataset verification: Passed")

    # 5. Construct independent expected label mapping

    expected_labels = {
        f"train:{index:05d}": int(label)
        for index, label in enumerate(
            train_dataset.targets
        )
    }

    expected_labels.update({
        f"test:{index:05d}": int(label)
        for index, label in enumerate(
            test_dataset.targets
        )
    })

    seen_ids = set()

    split_ids = {
        name: set()
        for name in EXPECTED_COUNTS
    }

    split_counts = Counter()

    class_counts = {
        name: Counter()
        for name in EXPECTED_COUNTS
    }

    observed_order = []

    # 6. Independently validate every CSV record

    with MANIFEST_PATH.open(
        encoding="utf-8",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        require(
            reader.fieldnames == EXPECTED_COLUMNS,
            "Unexpected manifest columns.",
        )

        for row in reader:

            require(
                set(row) == set(EXPECTED_COLUMNS),
                "Invalid manifest row structure.",
            )

            source_id = row["source_id"]

            split = row["split"]

            label = int(row["label"])

            require(
                source_id in expected_labels,
                f"Unknown source ID: {source_id}",
            )

            require(
                source_id not in seen_ids,
                f"Duplicate source ID: {source_id}",
            )

            require(
                split in EXPECTED_COUNTS,
                f"Unknown split: {split}",
            )

            require(
                label == expected_labels[source_id],
                f"Label mismatch: {source_id}",
            )

            if source_id.startswith("test:"):

                require(
                    split == "test",
                    f"Test leakage: {source_id}",
                )

            else:

                require(
                    split in TRAIN_SPLITS,
                    f"Invalid training assignment: {source_id}",
                )

            seen_ids.add(source_id)

            observed_order.append(source_id)

            split_ids[split].add(source_id)

            split_counts[split] += 1

            class_counts[split][label] += 1

    print("Source ID uniqueness: Passed")
    print("Original label alignment: Passed")
    print("Official test isolation: Passed")

    # 7. Verify complete dataset coverage

    require(
        seen_ids == set(expected_labels),
        "Missing or unexpected source identifiers.",
    )

    require(
        len(seen_ids)
        == metadata["manifest"]["total_records"]
        == metadata["manifest"]["unique_source_ids"]
        == 60000,
        "Manifest record count mismatch.",
    )

    require(
        observed_order == list(expected_labels),
        "Unexpected manifest record ordering.",
    )

    print("Complete source coverage: Passed")
    print("Manifest ordering: Passed")

    # 8. Verify split counts and class balance

    require(
        dict(split_counts) == EXPECTED_COUNTS,
        "Incorrect split sizes.",
    )

    for split, count in EXPECTED_COUNTS.items():

        expected_per_class = count // 10

        expected_distribution = {
            label: expected_per_class
            for label in range(10)
        }

        require(
            dict(class_counts[split])
            == expected_distribution,
            f"Class imbalance: {split}",
        )

        observed_distribution = {
            str(label): class_counts[split][label]
            for label in range(10)
        }

        require(
            observed_distribution
            == metadata["class_counts"][split],
            f"Class metadata mismatch: {split}",
        )

    print("Split size verification: Passed")
    print("Class balance verification: Passed")

    # 9. Check every pair of partitions

    comparisons = 0

    for first, second in combinations(
        EXPECTED_COUNTS, 2
    ):

        overlap = (
            split_ids[first]
            & split_ids[second]
        )

        require(
            not overlap,
            f"Split overlap: {first}, {second}",
        )

        comparisons += 1

    print("Pairwise comparisons:", comparisons)
    print("Pairwise split disjointness: Passed")

    # 10. Final report

    print("\nIndependent validation summary")
    print("-" * 45)

    for split in EXPECTED_COUNTS:

        print(
            f"{split}: {split_counts[split]}"
        )

    print("\nTotal records:", len(seen_ids))
    print("Duplicate source IDs: 0")
    print("Missing source IDs: 0")
    print("Cross-split overlaps: 0")
    print("Manifest SHA256:", manifest_hash)

    print("\nIndependent manifest validation: PASSED")
    print("No model training or evaluation was performed.")


if __name__ == "__main__":
    main()
