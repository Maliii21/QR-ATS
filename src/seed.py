
"""Random seed utilities for reproducible QR-ATS experiments."""

import os
import random

import numpy as np
import torch


SPLIT_SEED = 2026
MODEL_SEEDS = (42, 123, 2026)


def seed_everything(
    seed: int,
    deterministic: bool = True,
) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Seed must be an integer.")

    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be in the range [0, 2**32).")

    if deterministic:
        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            ":4096:8",
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside a DataLoader worker."""

    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create an independently seeded CPU random generator."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator
