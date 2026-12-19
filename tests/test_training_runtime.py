
"""Tests for QR-ATS GPU execution and runtime policies."""

import copy
import json
import os

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import src.training_runtime as runtime_module

from src.training_config import resolve_run_config

from src.training_runtime import (
    resolve_training_device,
    validate_training_device,
    collect_runtime_metadata,
    validate_deterministic_runtime,
    initialize_training_runtime,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def fake_cuda(monkeypatch):
    """Simulate CUDA availability without allocating GPU tensors."""

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: True,
    )

    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: 1,
    )

    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: 0,
    )

    properties = SimpleNamespace(
        name="Mock GPU",
        total_memory=16 * 1024 ** 3,
        major=7,
        minor=5,
    )

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: properties,
    )

    monkeypatch.setattr(
        torch.version,
        "cuda",
        "12.4",
    )

    monkeypatch.setattr(
        torch.backends.cudnn,
        "version",
        lambda: 90100,
    )

    return properties


@pytest.fixture
def deterministic_runtime(monkeypatch):
    """Simulate valid deterministic runtime settings."""

    monkeypatch.setattr(
        torch,
        "are_deterministic_algorithms_enabled",
        lambda: True,
    )

    monkeypatch.setattr(
        torch.backends.cudnn,
        "deterministic",
        True,
    )

    monkeypatch.setattr(
        torch.backends.cudnn,
        "benchmark",
        False,
    )

    monkeypatch.setenv(
        "CUBLAS_WORKSPACE_CONFIG",
        ":4096:8",
    )


@pytest.fixture
def mocked_seed(monkeypatch):
    """Replace seed initialization with a monitored mock."""

    mock = Mock()

    monkeypatch.setattr(
        runtime_module,
        "seed_everything",
        mock,
    )

    return mock


@pytest.fixture
def valid_run():
    """Return a fresh valid training run configuration."""

    return resolve_run_config(
        mode="full",
        seed=42,
    )


# ============================================================
# 1. Device resolution tests
# ============================================================


@pytest.mark.parametrize(
    "requested_device",
    ["auto", "cuda"],
)
def test_resolve_available_cuda(
    fake_cuda,
    requested_device,
):

    device = resolve_training_device(
        requested_device
    )

    assert isinstance(device, torch.device)
    assert device.type == "cuda"
    assert device.index == 0


@pytest.mark.parametrize(
    "requested_device",
    ["auto", "cuda"],
)
def test_no_cpu_fallback(
    monkeypatch,
    requested_device,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match="CUDA is required",
    ):

        resolve_training_device(
            requested_device
        )


@pytest.mark.parametrize(
    "requested_device",
    [
        "cpu",
        "mps",
        "cuda:0",
        "cuda:1",
        "",
        None,
        True,
        42,
    ],
)
def test_invalid_device_request(
    requested_device,
):

    with pytest.raises(ValueError):

        resolve_training_device(
            requested_device
        )


def test_cuda_available_without_devices(
    fake_cuda,
    monkeypatch,
):

    monkeypatch.setattr(
        torch.cuda,
        "device_count",
        lambda: 0,
    )

    with pytest.raises(
        RuntimeError,
        match="no CUDA device",
    ):

        resolve_training_device("auto")


def test_default_device_resolution(fake_cuda):

    assert resolve_training_device() == (
        torch.device("cuda:0")
    )


# ============================================================
# 2. Device validation tests
# ============================================================


@pytest.mark.parametrize(
    "device",
    [
        torch.device("cuda:0"),
        torch.device("cuda"),
    ],
)
def test_valid_cuda_device(
    fake_cuda,
    device,
):

    validate_training_device(device)


@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        torch.device("mps"),
    ],
)
def test_reject_non_cuda_device(device):

    with pytest.raises(
        ValueError,
        match="requires a CUDA device",
    ):

        validate_training_device(device)


@pytest.mark.parametrize(
    "device",
    ["cuda", None, 42],
)
def test_invalid_device_type(device):

    with pytest.raises(TypeError):

        validate_training_device(device)


def test_validate_cuda_when_unavailable(
    monkeypatch,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match="CUDA is not available",
    ):

        validate_training_device(
            torch.device("cuda:0")
        )


def test_invalid_cuda_device_index(fake_cuda):

    with pytest.raises(
        RuntimeError,
        match="Invalid CUDA device index",
    ):

        validate_training_device(
            torch.device("cuda:1")
        )


def test_invalid_current_cuda_device(
    fake_cuda,
    monkeypatch,
):

    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: 2,
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid CUDA device index",
    ):

        validate_training_device(
            torch.device("cuda")
        )


# ============================================================
# 3. Runtime metadata tests
# ============================================================


def test_runtime_metadata_fields(
    fake_cuda,
    deterministic_runtime,
):

    metadata = collect_runtime_metadata(
        torch.device("cuda:0")
    )

    expected_fields = {
        "python_version",
        "python_executable",
        "platform",
        "torch_version",
        "torchvision_version",
        "cuda_available",
        "cuda_version",
        "cudnn_version",
        "device",
        "device_index",
        "gpu_name",
        "gpu_total_memory_bytes",
        "gpu_compute_capability",
        "cuda_device_count",
        "deterministic_algorithms",
        "cudnn_deterministic",
        "cudnn_benchmark",
        "cublas_workspace_config",
        "execution_dtype",
        "mixed_precision_enabled",
    }

    assert set(metadata) == expected_fields

    assert metadata["cuda_available"] is True
    assert metadata["cuda_version"] == "12.4"
    assert metadata["cudnn_version"] == 90100

    assert metadata["device"] == "cuda:0"
    assert metadata["device_index"] == 0

    assert metadata["gpu_name"] == "Mock GPU"

    assert metadata["gpu_total_memory_bytes"] == (
        16 * 1024 ** 3
    )

    assert metadata["gpu_compute_capability"] == [
        7,
        5,
    ]

    assert metadata["cuda_device_count"] == 1

    assert metadata["deterministic_algorithms"] is True
    assert metadata["cudnn_deterministic"] is True
    assert metadata["cudnn_benchmark"] is False

    assert metadata["cublas_workspace_config"] == (
        ":4096:8"
    )

    assert metadata["execution_dtype"] == "float32"
    assert metadata["mixed_precision_enabled"] is False


def test_runtime_metadata_json_serializable(
    fake_cuda,
    deterministic_runtime,
):

    metadata = collect_runtime_metadata(
        torch.device("cuda:0")
    )

    encoded = json.dumps(
        metadata,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded == metadata


def test_runtime_metadata_implicit_device_index(
    fake_cuda,
    deterministic_runtime,
):

    metadata = collect_runtime_metadata(
        torch.device("cuda")
    )

    assert metadata["device"] == "cuda:0"
    assert metadata["device_index"] == 0


def test_runtime_metadata_rejects_cpu():

    with pytest.raises(ValueError):

        collect_runtime_metadata(
            torch.device("cpu")
        )


# ============================================================
# 4. Deterministic execution tests
# ============================================================


def test_valid_deterministic_runtime(
    deterministic_runtime,
):

    validate_deterministic_runtime()


def test_deterministic_algorithms_disabled(
    deterministic_runtime,
    monkeypatch,
):

    monkeypatch.setattr(
        torch,
        "are_deterministic_algorithms_enabled",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match="Deterministic algorithms",
    ):

        validate_deterministic_runtime()


def test_cudnn_deterministic_disabled(
    deterministic_runtime,
    monkeypatch,
):

    monkeypatch.setattr(
        torch.backends.cudnn,
        "deterministic",
        False,
    )

    with pytest.raises(
        RuntimeError,
        match="cuDNN deterministic",
    ):

        validate_deterministic_runtime()


def test_cudnn_benchmark_enabled(
    deterministic_runtime,
    monkeypatch,
):

    monkeypatch.setattr(
        torch.backends.cudnn,
        "benchmark",
        True,
    )

    with pytest.raises(
        RuntimeError,
        match="benchmarking",
    ):

        validate_deterministic_runtime()


@pytest.mark.parametrize(
    "workspace",
    [
        ":4096:8",
        ":16:8",
    ],
)
def test_valid_cublas_workspace(
    deterministic_runtime,
    monkeypatch,
    workspace,
):

    monkeypatch.setenv(
        "CUBLAS_WORKSPACE_CONFIG",
        workspace,
    )

    validate_deterministic_runtime()


@pytest.mark.parametrize(
    "workspace",
    [
        "",
        "invalid",
        ":1024:8",
    ],
)
def test_invalid_cublas_workspace(
    deterministic_runtime,
    monkeypatch,
    workspace,
):

    monkeypatch.setenv(
        "CUBLAS_WORKSPACE_CONFIG",
        workspace,
    )

    with pytest.raises(
        RuntimeError,
        match="CUBLAS_WORKSPACE_CONFIG",
    ):

        validate_deterministic_runtime()


def test_missing_cublas_workspace(
    deterministic_runtime,
    monkeypatch,
):

    monkeypatch.delenv(
        "CUBLAS_WORKSPACE_CONFIG",
        raising=False,
    )

    with pytest.raises(
        RuntimeError,
        match="CUBLAS_WORKSPACE_CONFIG",
    ):

        validate_deterministic_runtime()


# ============================================================
# 5. Runtime initialization tests
# ============================================================


@pytest.mark.parametrize(
    "mode, seed",
    [
        ("pilot", 42),
        ("full", 42),
        ("full", 123),
        ("full", 2026),
    ],
)
def test_initialize_valid_training_runtime(
    fake_cuda,
    deterministic_runtime,
    mocked_seed,
    mode,
    seed,
):

    run = resolve_run_config(
        mode=mode,
        seed=seed,
    )

    result = initialize_training_runtime(run)

    assert result["device"] == torch.device(
        "cuda:0"
    )

    assert result["seed"] == seed

    assert result["num_workers"] == (
        run["runtime"]["num_workers"]
    )

    assert result["pin_memory"] is True

    metadata = result["metadata"]

    assert metadata["seed"] == seed
    assert metadata["pin_memory"] is True
    assert metadata["gpu_name"] == "Mock GPU"

    assert metadata["num_workers"] == (
        run["runtime"]["num_workers"]
    )

    mocked_seed.assert_called_once_with(
        seed,
        deterministic=True,
    )


@pytest.mark.parametrize(
    "mode, seed",
    [
        ("pilot", 42),
        ("full", 42),
        ("full", 123),
        ("full", 2026),
    ],
)
def test_initialize_blocks_cpu_training(
    monkeypatch,
    mocked_seed,
    mode,
    seed,
):

    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    run = resolve_run_config(
        mode=mode,
        seed=seed,
    )

    with pytest.raises(
        RuntimeError,
        match="CUDA is required",
    ):

        initialize_training_runtime(run)

    mocked_seed.assert_not_called()


@pytest.mark.parametrize(
    "run_config",
    [
        None,
        [],
        "invalid",
    ],
)
def test_initialize_invalid_run_type(
    run_config,
):

    with pytest.raises(TypeError):

        initialize_training_runtime(
            run_config
        )


@pytest.mark.parametrize(
    "requires_cuda",
    [
        False,
        None,
        1,
    ],
)
def test_initialize_requires_cuda_flag(
    valid_run,
    requires_cuda,
):

    valid_run["requires_cuda"] = requires_cuda

    with pytest.raises(
        ValueError,
        match="must require CUDA",
    ):

        initialize_training_runtime(
            valid_run
        )


@pytest.mark.parametrize(
    "seed",
    [
        True,
        999,
        42.0,
        None,
    ],
)
def test_initialize_invalid_seed(
    valid_run,
    seed,
):

    valid_run["seed"] = seed

    with pytest.raises(
        ValueError,
        match="Invalid model seed",
    ):

        initialize_training_runtime(
            valid_run
        )


def test_initialize_rejects_invalid_runtime(
    valid_run,
):

    valid_run["runtime"]["device"] = "cpu"

    with pytest.raises(ValueError):

        initialize_training_runtime(
            valid_run
        )


def test_initialize_does_not_mutate_run_config(
    fake_cuda,
    deterministic_runtime,
    mocked_seed,
    valid_run,
):

    original = copy.deepcopy(valid_run)

    initialize_training_runtime(valid_run)

    assert valid_run == original


def test_initialize_preserves_worker_count(
    fake_cuda,
    deterministic_runtime,
    mocked_seed,
    valid_run,
):

    valid_run["runtime"]["num_workers"] = 4

    result = initialize_training_runtime(
        valid_run
    )

    assert result["num_workers"] == 4

    assert result["metadata"][
        "num_workers"
    ] == 4


def test_initialize_rejects_invalid_determinism(
    fake_cuda,
    deterministic_runtime,
    mocked_seed,
    valid_run,
    monkeypatch,
):

    monkeypatch.setattr(
        torch,
        "are_deterministic_algorithms_enabled",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match="Deterministic algorithms",
    ):

        initialize_training_runtime(
            valid_run
        )

    mocked_seed.assert_called_once_with(
        42,
        deterministic=True,
    )
