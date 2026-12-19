
"""Train the QR-ATS CIFAR-10 backbone on CUDA."""

import argparse
import csv
import json
import math
import os
import subprocess
import time

from pathlib import Path

from src.data import build_dataloader, sha256_file
from src.model import build_model

from src.training_config import resolve_run_config
from src.training_runtime import initialize_training_runtime

from src.optimization import (
    build_optimization_components,
    get_current_learning_rate,
    expected_learning_rate,
)

from src.train import (
    train_one_epoch,
    validate_one_epoch,
)

from src.checkpoint import (
    save_epoch_checkpoint,
    resume_checkpoint,
    checkpoint_sha256,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs/backbone.yaml"


def parse_args():

    parser = argparse.ArgumentParser(
        description="Train the QR-ATS backbone on CUDA."
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=["pilot", "full"],
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=[42, 123, 2026],
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data",
    )

    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    return parser.parse_args()


def git_commit():

    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()


def collect_provenance():

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()

    if status:

        raise RuntimeError(
            "Commit project changes before training."
        )

    files = {
        "config_sha256": CONFIG_PATH,
        "split_manifest_sha256": (
            PROJECT_ROOT / "manifests/split_ids.csv"
        ),
        "split_metadata_sha256": (
            PROJECT_ROOT / "manifests/split_metadata.json"
        ),
        "normalization_sha256": (
            PROJECT_ROOT / "manifests/normalization.json"
        ),
        "dataset_metadata_sha256": (
            PROJECT_ROOT / "manifests/dataset_metadata.json"
        ),
    }

    provenance = {
        key: sha256_file(path)
        for key, path in files.items()
    }

    provenance["git_commit"] = git_commit()

    return provenance


def verify_dataset(data_root):

    metadata_path = (
        PROJECT_ROOT / "manifests/dataset_metadata.json"
    )

    with metadata_path.open(
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    archive = (
        data_root / metadata["archive"]["filename"]
    )

    expected = metadata["archive"]["observed_sha256"]

    actual = sha256_file(archive)

    if actual != expected:

        raise RuntimeError(
            "CIFAR-10 archive checksum mismatch."
        )

    return actual


def write_json(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    os.replace(temporary, path)


def write_history(path, history):

    if not history:
        return

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0]),
        )

        writer.writeheader()
        writer.writerows(history)

    os.replace(temporary, path)


def main():

    args = parse_args()

    run_config = resolve_run_config(
        mode=args.mode,
        seed=args.seed,
        config_path=CONFIG_PATH,
    )

    # Fail before loading data or creating a model
    # when CUDA is unavailable.

    runtime = initialize_training_runtime(
        run_config
    )

    device = runtime["device"]

    provenance = collect_provenance()

    provenance["dataset_archive_sha256"] = (
        verify_dataset(args.data_root)
    )

    run_id = run_config["run_id"]

    run_dir = (
        args.output_root.resolve() / run_id
    )

    checkpoint_dir = run_dir / "checkpoints"

    last_path = checkpoint_dir / "last.pt"

    best_path = checkpoint_dir / "best.pt"

    logs_path = run_dir / "backbone_logs.csv"

    metadata_path = run_dir / "run_metadata.json"

    if args.resume:

        if not last_path.is_file():

            raise FileNotFoundError(last_path)

        if not best_path.is_file():

            raise FileNotFoundError(best_path)

    elif run_dir.exists() and any(run_dir.iterdir()):

        raise RuntimeError(
            f"Run directory already contains files: "
            f"{run_dir}. Use --resume or a new output root."
        )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("QR-ATS BACKBONE TRAINING")
    print("Run ID:", run_id)
    print("Device:", device)
    print("Seed:", run_config["seed"])
    print("Epochs:", run_config["epochs"])
    print("Output:", run_dir)
    print("=" * 60)

    train_loader = build_dataloader(
        split="classifier_train",
        seed=run_config["seed"],
        root=args.data_root,
        config_path=CONFIG_PATH,
        pin_memory=runtime["pin_memory"],
    )

    val_loader = build_dataloader(
        split="classifier_val",
        seed=run_config["seed"],
        root=args.data_root,
        config_path=CONFIG_PATH,
        pin_memory=runtime["pin_memory"],
    )

    model = build_model(
        config_path=CONFIG_PATH
    ).to(device)

    components = build_optimization_components(
        model,
        run_config,
    )

    criterion = components["criterion"].to(device)

    optimizer = components["optimizer"]

    scheduler = components["scheduler"]

    start_epoch = 1
    best_val_nll = float("inf")
    best_epoch = None
    history = []

    if args.resume:

        restored = resume_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            run_config=run_config,
            provenance=provenance,
            train_generator=train_loader.generator,
            val_generator=val_loader.generator,
        )

        start_epoch = restored["start_epoch"]

        best_val_nll = restored["best_val_nll"]

        best_epoch = restored["best_epoch"]

        history = restored["history"]

        write_history(
            logs_path,
            history,
        )

        print("Resuming from epoch:", start_epoch)

    metadata = {
        "run_id": run_id,
        "run_config": run_config,
        "runtime": runtime["metadata"],
        "provenance": provenance,
        "status": "running",
    }

    write_json(
        metadata_path,
        metadata,
    )

    for epoch in range(
        start_epoch,
        run_config["epochs"] + 1,
    ):

        started = time.perf_counter()

        learning_rate = get_current_learning_rate(
            optimizer
        )

        expected_lr = expected_learning_rate(
            epoch - 1
        )

        if not math.isclose(
            learning_rate,
            expected_lr,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):

            raise RuntimeError(
                "Unexpected learning rate."
            )

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        # Advance the scheduler once per completed epoch.

        scheduler.step()

        next_lr = get_current_learning_rate(
            optimizer
        )

        elapsed = time.perf_counter() - started

        is_best = (
            val_metrics["nll"] < best_val_nll
        )

        row = {
            "run_id": run_id,
            "mode": run_config["mode"],
            "seed": run_config["seed"],
            "epoch": epoch,
            "learning_rate": learning_rate,
            "next_learning_rate": next_lr,
            "train_loss": train_metrics["loss"],
            "train_nll": train_metrics["nll"],
            "train_accuracy": train_metrics["accuracy"],
            "train_samples": train_metrics["num_samples"],
            "val_loss": val_metrics["loss"],
            "val_nll": val_metrics["nll"],
            "val_accuracy": val_metrics["accuracy"],
            "val_samples": val_metrics["num_samples"],
            "epoch_seconds": elapsed,
            "is_best": is_best,
        }

        history.append(row)

        saved = save_epoch_checkpoint(
            output_dir=checkpoint_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            run_config=run_config,
            runtime_metadata=runtime["metadata"],
            provenance=provenance,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best_val_nll=best_val_nll,
            best_epoch=best_epoch,
            history=history,
            train_generator=train_loader.generator,
            val_generator=val_loader.generator,
        )

        best_val_nll = saved["best_val_nll"]

        best_epoch = saved["best_epoch"]

        write_history(
            logs_path,
            history,
        )

        print(
            f"Epoch {epoch:02d}/"
            f"{run_config['epochs']:02d} | "
            f"Train NLL: {train_metrics['nll']:.4f} | "
            f"Train Acc: "
            f"{train_metrics['accuracy']:.2%} | "
            f"Val NLL: {val_metrics['nll']:.4f} | "
            f"Val Acc: "
            f"{val_metrics['accuracy']:.2%} | "
            f"LR: {learning_rate:.6f} | "
            f"Time: {elapsed:.1f}s",
            flush=True,
        )

        if saved["is_best"]:

            print(
                "New best checkpoint saved.",
                flush=True,
            )

    if len(history) != run_config["epochs"]:

        raise RuntimeError(
            "Incomplete training history."
        )

    if best_epoch is None:

        raise RuntimeError(
            "No best checkpoint was selected."
        )

    metadata.update({
        "status": "completed",
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_nll": best_val_nll,
        "best_checkpoint_sha256": (
            checkpoint_sha256(best_path)
        ),
        "last_checkpoint_sha256": (
            checkpoint_sha256(last_path)
        ),
        "total_epoch_seconds": sum(
            row["epoch_seconds"]
            for row in history
        ),
        "research_eligible": (
            run_config["research_eligible"]
        ),
    })

    write_json(
        metadata_path,
        metadata,
    )

    print()
    print("=" * 60)
    print("TRAINING COMPLETED")
    print("Run:", run_id)
    print("Best epoch:", best_epoch)
    print("Best validation NLL:", best_val_nll)
    print("Best checkpoint:", best_path)
    print("Training logs:", logs_path)
    print("Metadata:", metadata_path)
    print("=" * 60)


if __name__ == "__main__":

    main()
