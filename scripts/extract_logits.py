"""Extract clean calibration logits from frozen backbones."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.data import build_dataloader, validate_model_batch
from src.model import build_model, forward_logits
from src.checkpoint import load_frozen_model
from src.contracts import validate_logit_record, logit_key


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEEDS = (42, 123, 2026)

SPLITS = (
    "classifier_val",
    "calibrator_fit",
    "calibrator_dev",
)

EXPECTED_COUNTS = {
    "classifier_val": 5000,
    "calibrator_fit": 4000,
    "calibrator_dev": 1000,
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1048576), b""):
            digest.update(chunk)

    return digest.hexdigest()


def find_checkpoint(root, seed):
    matches = list(
        root.rglob(
            f"full_seed_{seed}/checkpoints/best.pt"
        )
    )

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one checkpoint for seed {seed}, "
            f"found {len(matches)}"
        )

    checkpoint = matches[0]

    metadata_path = (
        checkpoint.parent.parent / "run_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata["status"] != "completed":
        raise RuntimeError("Training is incomplete.")

    digest = sha256_file(checkpoint)

    if digest != metadata["best_checkpoint_sha256"]:
        raise RuntimeError("Checkpoint hash mismatch.")

    return checkpoint, digest


@torch.inference_mode()
def extract_split(
    model,
    seed,
    split,
    data_root,
    device,
):
    loader = build_dataloader(
        split=split,
        seed=seed,
        root=data_root,
        pin_memory=device.type == "cuda",
    )

    records = []
    keys = set()

    for batch in loader:
        validate_model_batch(
            batch,
            expected_split=split,
        )

        images = batch["image"].to(
            device,
            non_blocking=device.type == "cuda",
        )

        logits = (
            forward_logits(model, images)
            .cpu()
            .numpy()
        )

        for i in range(len(logits)):
            record = {
                "source_id": batch["source_id"][i],
                "split": split,
                "label": int(batch["label"][i]),
                "corruption_type": "clean",
                "family": "clean",
                "severity": 0,
                "model_seed": seed,
                "logits": logits[i].astype(
                    np.float32,
                    copy=True,
                ),
            }

            validate_logit_record(record)

            key = logit_key(record)

            if key in keys:
                raise RuntimeError(
                    f"Duplicate logit key: {key}"
                )

            keys.add(key)
            records.append(record)

    if len(records) != EXPECTED_COUNTS[split]:
        raise RuntimeError(
            f"Unexpected sample count for {split}"
        )

    return records


def save_records(
    records,
    seed,
    split,
    checkpoint_hash,
    output_root,
    device,
):
    folder = (
        output_root / f"seed_{seed}" / split
    )

    folder.mkdir(parents=True, exist_ok=True)

    output_path = folder / "logits.npz"
    metadata_path = folder / "metadata.json"

    if output_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"Output already exists: {folder}"
        )

    count = len(records)

    np.savez_compressed(
        output_path,
        source_ids=np.array(
            [r["source_id"] for r in records],
            dtype=str,
        ),
        labels=np.array(
            [r["label"] for r in records],
            dtype=np.int64,
        ),
        logits=np.stack(
            [r["logits"] for r in records]
        ).astype(np.float32),
        split=np.array(split),
        model_seed=np.array(seed),
        corruption_types=np.full(count, "clean"),
        families=np.full(count, "clean"),
        severities=np.zeros(count, dtype=np.int64),
    )

    metadata = {
        "model_seed": seed,
        "split": split,
        "num_samples": count,
        "logit_dimension": 10,
        "dtype": "float32",
        "data_condition": "clean",
        "checkpoint_sha256": checkpoint_hash,
        "output_sha256": sha256_file(output_path),
        "manifest_sha256": sha256_file(
            PROJECT_ROOT / "manifests/split_ids.csv"
        ),
        "normalization_sha256": sha256_file(
            PROJECT_ROOT / "manifests/normalization.json"
        ),
        "config_sha256": sha256_file(
            PROJECT_ROOT / "configs/backbone.yaml"
        ),
        "device": str(device),
        "torch_version": str(torch.__version__),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(
        f"Seed {seed} | {split} | "
        f"{count} records saved",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Extract frozen backbone logits."
    )

    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=list(SEEDS),
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=[
            "calibrator_fit",
            "calibrator_dev",
        ],
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}", flush=True)

    for seed in args.seeds:
        checkpoint, checkpoint_hash = find_checkpoint(
            args.checkpoint_root,
            seed,
        )

        model = build_model()

        model = load_frozen_model(
            model,
            checkpoint,
            device,
        )

        model.eval()
        model.requires_grad_(False)

        for split in args.splits:
            records = extract_split(
                model,
                seed,
                split,
                args.data_root,
                device,
            )

            save_records(
                records,
                seed,
                split,
                checkpoint_hash,
                args.output_root,
                device,
            )

        del model

    print("LOGIT EXTRACTION COMPLETED", flush=True)


if __name__ == "__main__":
    main()