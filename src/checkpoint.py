
"""Checkpoint management for QR-ATS backbone training."""

import math
import os
import random
import hashlib

from pathlib import Path

import numpy as np
import torch


def capture_rng_state():
    """Capture random states for epoch-boundary resume."""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state):
    """Restore saved random states."""

    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(
        state["torch"].cpu()
    )

    if state["cuda"] is not None:

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required to restore this run."
            )

        torch.cuda.set_rng_state_all([
            value.cpu()
            for value in state["cuda"]
        ])


def atomic_save(payload, path):
    """Save a checkpoint using a temporary file."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:

        torch.save(
            payload,
            temporary_path,
        )

        os.replace(
            temporary_path,
            path,
        )

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    return path


def checkpoint_sha256(path):
    """Calculate the SHA-256 hash of a checkpoint."""

    with Path(path).open("rb") as file:

        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def save_epoch_checkpoint(
    output_dir,
    model,
    optimizer,
    scheduler,
    epoch,
    run_config,
    runtime_metadata,
    provenance,
    train_metrics,
    val_metrics,
    best_val_nll,
    best_epoch,
    history,
    train_generator,
    val_generator,
):
    """Save the latest state and update the best model."""

    if type(epoch) is not int:
        raise TypeError("Epoch must be an integer.")

    if not 1 <= epoch <= run_config["epochs"]:
        raise ValueError("Invalid epoch number.")

    val_nll = float(val_metrics["nll"])

    if not math.isfinite(val_nll) or val_nll < 0:
        raise ValueError("Invalid validation NLL.")

    output_dir = Path(output_dir)

    is_best = val_nll < best_val_nll

    if is_best:

        best_val_nll = val_nll
        best_epoch = epoch

    payload = {
        "format_version": 1,
        "run_id": run_config["run_id"],
        "mode": run_config["mode"],
        "seed": run_config["seed"],
        "epoch": epoch,
        "run_config": run_config,
        "runtime_metadata": runtime_metadata,
        "provenance": provenance,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_val_nll": best_val_nll,
        "best_epoch": best_epoch,
        "history": history,
        "rng_state": capture_rng_state(),
        "train_generator_state": (
            train_generator.get_state()
        ),
        "val_generator_state": (
            val_generator.get_state()
        ),
    }

    if is_best:

        atomic_save(
            payload,
            output_dir / "best.pt",
        )

    atomic_save(
        payload,
        output_dir / "last.pt",
    )

    return {
        "is_best": is_best,
        "best_val_nll": best_val_nll,
        "best_epoch": best_epoch,
        "last_checkpoint": str(
            output_dir / "last.pt"
        ),
        "best_checkpoint": str(
            output_dir / "best.pt"
        ),
    }


def resume_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    run_config,
    provenance,
    train_generator,
    val_generator,
):
    """Restore a trusted checkpoint from the same run."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    # Only load checkpoints created by our own runs.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["format_version"] != 1:
        raise ValueError(
            "Unsupported checkpoint format."
        )

    if checkpoint["run_config"] != run_config:
        raise ValueError(
            "Checkpoint configuration mismatch."
        )

    if checkpoint["provenance"] != provenance:
        raise ValueError(
            "Checkpoint provenance mismatch."
        )

    epoch = checkpoint["epoch"]

    if not 1 <= epoch <= run_config["epochs"]:
        raise ValueError(
            "Invalid checkpoint epoch."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    train_generator.set_state(
        checkpoint["train_generator_state"].cpu()
    )

    val_generator.set_state(
        checkpoint["val_generator_state"].cpu()
    )

    restore_rng_state(
        checkpoint["rng_state"]
    )

    return {
        "start_epoch": epoch + 1,
        "best_val_nll": checkpoint["best_val_nll"],
        "best_epoch": checkpoint["best_epoch"],
        "history": checkpoint["history"],
    }


def load_frozen_model(
    model,
    checkpoint_path,
    device,
):
    """Load the selected backbone for logits extraction."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)

    model.eval()

    model.requires_grad_(False)

    return model
