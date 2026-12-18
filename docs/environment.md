# Development Environment

## Project

QR-ATS — Quality-Residual Adaptive Temperature Scaling

## Local Development

- Operating system: Windows (64-bit)
- Python: 3.11.18
- Environment manager: Conda
- Environment directory: `.venv`
- PyTorch: 2.16.0+cpu
- Torchvision: 0.29.2+cpu
- Compute device: CPU

## Environment Setup

From the repository root:

```powershell
conda create --prefix .venv python=3.11.18 -y
conda activate .\.venv
python -m pip install -r requirements.txt
```

## Initial Validation

| Check | Status |
|---|---|
| Dependency consistency | Passed |
| Library imports | Passed |
| ResNet-18 forward pass | Passed |
| Input shape: (2, 3, 32, 32) | Passed |
| Output shape: (2, 10) | Passed |
| Finite logits | Passed |
| Git ignore rules | Passed |

The initial model smoke test used synthetic inputs and untrained weights. It does not represent experimental performance.

## Reproducibility

Direct dependencies are pinned in `requirements.txt`.

The installed Windows CPU dependency snapshot is recorded in `requirements-lock-cpu-windows.txt`.

## GPU Training

A separate GPU environment will be configured and validated before full-scale training.

GPU hardware, CUDA version, package versions, random seeds, and training configurations will be recorded for experimental reproducibility.