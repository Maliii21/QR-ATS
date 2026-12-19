
"""Backbone training and validation for QR-ATS."""

import math

import torch

from torch import nn

from src.data import validate_model_batch
from src.model import forward_logits
from src.training_runtime import validate_training_device
from src.optimization import get_current_learning_rate


class EpochMetrics:
    """Accumulate sample-weighted classification metrics."""

    def __init__(self):

        self.loss_sum = 0.0
        self.correct = 0
        self.num_samples = 0
        self.num_batches = 0

    @torch.no_grad()
    def update(self, logits, labels, loss):

        batch_size = labels.size(0)

        loss_value = float(loss.detach().item())

        if not math.isfinite(loss_value):
            raise ValueError("Non-finite loss detected.")

        if batch_size <= 0:
            raise ValueError("Empty batch detected.")

        predictions = logits.detach().argmax(dim=1)

        correct = (
            predictions == labels
        ).sum().item()

        self.loss_sum += loss_value * batch_size
        self.correct += int(correct)
        self.num_samples += batch_size
        self.num_batches += 1

    def compute(self):

        if self.num_samples == 0:
            raise ValueError("No samples were processed.")

        mean_loss = self.loss_sum / self.num_samples

        return {
            "loss": mean_loss,
            "nll": mean_loss,
            "accuracy": self.correct / self.num_samples,
            "correct": self.correct,
            "num_samples": self.num_samples,
            "num_batches": self.num_batches,
        }


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
):
    """Train the backbone for one epoch on classifier_train."""

    validate_training_device(device)

    model.train()

    metrics = EpochMetrics()

    learning_rate = get_current_learning_rate(
        optimizer
    )

    for batch in dataloader:

        validate_model_batch(
            batch,
            expected_split="classifier_train",
        )

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        logits = forward_logits(model, images)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        loss.backward()

        optimizer.step()

        metrics.update(
            logits,
            labels,
            loss,
        )

    result = metrics.compute()

    if result["num_samples"] != 40000:
        raise RuntimeError(
            "Unexpected classifier_train sample count."
        )

    result["learning_rate"] = learning_rate

    return result


@torch.inference_mode()
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
):
    """Evaluate the backbone on classifier_val only."""

    validate_training_device(device)

    model.eval()

    metrics = EpochMetrics()

    for batch in dataloader:

        validate_model_batch(
            batch,
            expected_split="classifier_val",
        )

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        logits = forward_logits(model, images)

        loss = criterion(logits, labels)

        metrics.update(
            logits,
            labels,
            loss,
        )

    result = metrics.compute()

    if result["num_samples"] != 5000:
        raise RuntimeError(
            "Unexpected classifier_val sample count."
        )

    return result
