
"""Download and verify the original CIFAR-10 dataset."""

import hashlib
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"

EXPECTED_ARCHIVE_MD5 = (
    "c58f30108f718f92721af3b95e74349a"
)

EXPECTED_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def calculate_checksum(
    path: Path,
    algorithm: str,
) -> str:
    """Calculate a file checksum in chunks."""

    hasher = hashlib.new(algorithm)

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def main() -> None:
    """Download CIFAR-10 and verify dataset integrity."""

    DATA_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Dataset root:", DATA_ROOT)
    print("Downloading or verifying CIFAR-10...")

    train_dataset = CIFAR10(
        root=str(DATA_ROOT),
        train=True,
        download=True,
        transform=None,
    )

    test_dataset = CIFAR10(
        root=str(DATA_ROOT),
        train=False,
        download=False,
        transform=None,
    )

    assert len(train_dataset) == 50000
    assert len(test_dataset) == 10000

    assert train_dataset.data.shape == (
        50000, 32, 32, 3
    )

    assert test_dataset.data.shape == (
        10000, 32, 32, 3
    )

    assert train_dataset.data.dtype == np.uint8
    assert test_dataset.data.dtype == np.uint8

    assert train_dataset.classes == EXPECTED_CLASSES
    assert test_dataset.classes == EXPECTED_CLASSES

    train_labels = np.asarray(
        train_dataset.targets
    )

    assert train_labels.shape == (50000,)

    assert np.all(
        (train_labels >= 0)
        & (train_labels < 10)
    )

    class_counts = np.bincount(
        train_labels,
        minlength=10,
    )

    assert np.all(class_counts == 5000)

    class_map_path = (
        PROJECT_ROOT
        / "manifests"
        / "class_map.json"
    )

    with class_map_path.open(
        encoding="utf-8"
    ) as file:
        class_map = json.load(file)

    assert class_map == {
        str(index): name
        for index, name in enumerate(
            EXPECTED_CLASSES
        )
    }

    archive_path = (
        DATA_ROOT / "cifar-10-python.tar.gz"
    )

    if archive_path.is_file():

        archive_md5 = calculate_checksum(
            archive_path,
            "md5",
        )

        if archive_md5 != EXPECTED_ARCHIVE_MD5:
            raise RuntimeError(
                "CIFAR-10 archive checksum mismatch."
            )

        print("Archive MD5:", archive_md5)

        print(
            "Archive SHA256:",
            calculate_checksum(
                archive_path,
                "sha256",
            ),
        )

        print("Archive integrity: Passed")

    else:
        print(
            "Archive not found. Extracted files "
            "were verified by torchvision."
        )

    print("\nDataset summary")
    print("-" * 40)

    print("Training images:", len(train_dataset))
    print("Official test images:", len(test_dataset))
    print("Training shape:", train_dataset.data.shape)
    print("Test shape:", test_dataset.data.shape)
    print("Image dtype:", train_dataset.data.dtype)
    print("Number of classes:", len(EXPECTED_CLASSES))

    print("\nTraining class distribution")

    for index, name in enumerate(EXPECTED_CLASSES):
        print(f"{index}: {name}: {class_counts[index]}")

    print("\nClass map verification: Passed")
    print("Dataset integrity checks: Passed")
    print("No model evaluation was performed.")
    print("CIFAR-10 preparation completed.")


if __name__ == "__main__":
    main()
