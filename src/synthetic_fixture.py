
"""Synthetic fixtures for QR-ATS interface testing.

These records are artificial and must never be used
as experimental training or evaluation data.
"""

import numpy as np

from src.contracts import (
    CORRUPTION_TO_FAMILY,
    IMAGE_SHAPE,
    LOGIT_DIM,
    QUALITY_DIM,
    validate_dataset_record,
    validate_logit_record,
    validate_quality_record,
    ensure_unique_keys,
    logit_key,
)

from src.seed import MODEL_SEEDS


FIXTURE_SEED = 2026


def make_synthetic_fixture(
    seed: int = FIXTURE_SEED,
) -> dict:
    """Generate deterministic synthetic interface records."""

    rng = np.random.default_rng(seed)

    image_records = []
    logit_records = []
    quality_records = []

    for index in range(20):

        source_id = f"train:{index:05d}"

        split = (
            "calibrator_fit"
            if index < 10
            else "calibrator_dev"
        )

        label = index % 10

        for corruption_type, family in (
            CORRUPTION_TO_FAMILY.items()
        ):

            severity = (
                0 if corruption_type == "clean"
                else index % 5 + 1
            )

            metadata = {
                "source_id": source_id,
                "split": split,
                "label": label,
                "corruption_type": corruption_type,
                "family": family,
                "severity": severity,
            }

            image_record = {
                **metadata,
                "image_rgb": rng.integers(
                    0,
                    256,
                    size=IMAGE_SHAPE,
                    dtype=np.uint8,
                ),
            }

            validate_dataset_record(image_record)
            image_records.append(image_record)

            quality_record = {
                **metadata,
                "quality_features": rng.random(
                    QUALITY_DIM,
                    dtype=np.float32,
                ),
            }

            validate_quality_record(quality_record)
            quality_records.append(quality_record)

            for model_seed in MODEL_SEEDS:

                logit_record = {
                    **metadata,
                    "model_seed": model_seed,
                    "logits": rng.standard_normal(
                        LOGIT_DIM
                    ).astype(np.float32),
                }

                validate_logit_record(logit_record)
                logit_records.append(logit_record)

    ensure_unique_keys(image_records)
    ensure_unique_keys(quality_records)

    ensure_unique_keys(
        logit_records,
        key_fn=logit_key,
    )

    return {
        "synthetic": True,
        "fixture_seed": seed,
        "images": image_records,
        "logits": logit_records,
        "quality": quality_records,
    }
