
"""GPU execution and reproducibility policies for QR-ATS."""

import os
import platform
import sys

import torch
import torchvision

from src.seed import MODEL_SEEDS, seed_everything

from src.training_config import validate_runtime_section


# ============================================================
# GPU device resolution
# ============================================================


def resolve_training_device(
    requested_device: str = "auto",
) -> torch.device:
    """Resolve a CUDA device without allowing CPU fallback."""

    if (
        not isinstance(requested_device, str)
        or requested_device not in ("auto", "cuda")
    ):

        raise ValueError(
            "Training device must be 'auto' or 'cuda'."
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for backbone training. "
            "Use a GPU-enabled Google Colab runtime. "
            "CPU fallback is disabled."
        )

    if torch.cuda.device_count() < 1:

        raise RuntimeError(
            "CUDA is available but no CUDA device "
            "was detected."
        )

    return torch.device("cuda:0")


# ============================================================
# Training device validation
# ============================================================


def validate_training_device(
    device: torch.device,
) -> None:
    """Require a valid and available CUDA device."""

    if not isinstance(device, torch.device):

        raise TypeError(
            "device must be a torch.device."
        )

    if device.type != "cuda":

        raise ValueError(
            "Actual training requires a CUDA device."
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    device_index = device.index

    if device_index is None:

        device_index = torch.cuda.current_device()

    if not 0 <= device_index < torch.cuda.device_count():

        raise RuntimeError(
            f"Invalid CUDA device index: {device_index}."
        )


# ============================================================
# Runtime metadata
# ============================================================


def collect_runtime_metadata(
    device: torch.device,
) -> dict:
    """Collect environment metadata for reproducibility."""

    validate_training_device(device)

    device_index = device.index

    if device_index is None:

        device_index = torch.cuda.current_device()

    properties = torch.cuda.get_device_properties(
        device_index
    )

    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(
            torchvision.__version__
        ),
        "cuda_available": True,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": f"cuda:{device_index}",
        "device_index": device_index,
        "gpu_name": properties.name,
        "gpu_total_memory_bytes": int(
            properties.total_memory
        ),
        "gpu_compute_capability": [
            int(properties.major),
            int(properties.minor),
        ],
        "cuda_device_count": torch.cuda.device_count(),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_deterministic": (
            torch.backends.cudnn.deterministic
        ),
        "cudnn_benchmark": (
            torch.backends.cudnn.benchmark
        ),
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        ),
        "execution_dtype": "float32",
        "mixed_precision_enabled": False,
    }


# ============================================================
# Deterministic runtime validation
# ============================================================


def validate_deterministic_runtime() -> None:
    """Verify the configured deterministic execution policy."""

    if not torch.are_deterministic_algorithms_enabled():

        raise RuntimeError(
            "Deterministic algorithms must be enabled."
        )

    if not torch.backends.cudnn.deterministic:

        raise RuntimeError(
            "cuDNN deterministic mode must be enabled."
        )

    if torch.backends.cudnn.benchmark:

        raise RuntimeError(
            "cuDNN benchmarking must be disabled."
        )

    workspace_config = os.environ.get(
        "CUBLAS_WORKSPACE_CONFIG"
    )

    if workspace_config not in (
        ":4096:8",
        ":16:8",
    ):

        raise RuntimeError(
            "Invalid CUBLAS_WORKSPACE_CONFIG for "
            "deterministic CUDA execution."
        )


# ============================================================
# Training runtime initialization
# ============================================================


def initialize_training_runtime(
    run_config: dict,
) -> dict:
    """Initialize a validated GPU training environment."""

    if not isinstance(run_config, dict):

        raise TypeError(
            "run_config must be a dictionary."
        )

    if run_config.get("requires_cuda") is not True:

        raise ValueError(
            "Training runs must require CUDA."
        )

    seed = run_config.get("seed")

    if (
        type(seed) is not int
        or seed not in MODEL_SEEDS
    ):

        raise ValueError(
            f"Invalid model seed: {seed!r}."
        )

    runtime = validate_runtime_section(
        run_config.get("runtime")
    )

    # Reject CPU-only environments before initializing
    # the model, optimizer, or training data.

    device = resolve_training_device(
        runtime["device"]
    )

    # Configure reproducibility before model construction.

    seed_everything(
        seed,
        deterministic=runtime["deterministic"],
    )

    validate_deterministic_runtime()

    validate_training_device(device)

    metadata = collect_runtime_metadata(device)

    metadata.update({
        "seed": seed,
        "num_workers": runtime["num_workers"],
        "pin_memory": True,
    })

    return {
        "device": device,
        "seed": seed,
        "num_workers": runtime["num_workers"],
        "pin_memory": True,
        "metadata": metadata,
    }
