"""Six image-quality descriptors q (Student 2).

Input: raw RGB uint8 images [N, 32, 32, 3], converted to float in [0, 1]
before any backbone normalisation. Grayscale g = 0.299R + 0.587G + 0.114B.

Order (must match src.contracts.QUALITY_FEATURE_NAMES):
 0 brightness  mean(g)
 1 contrast    population std(g)
 2 sharpness   log(var(Laplacian3x3(g)) + 1e-6)
 3 noise       median(|g - median3x3(g)|)
 4 clipping    fraction of g <= 0.02 or g >= 0.98
 5 blockiness  mean |neighbour diff| across 8-px grid boundaries
               minus mean |neighbour diff| elsewhere (both axes)

Border handling for the 3x3 filters: symmetric padding
(identical to scipy.ndimage mode='reflect').

These are degradation descriptors, NOT measures of correctness.
No labels, corruption type, severity or clean reference images are used.
"""

from __future__ import annotations

import numpy as np

from src.contracts import QUALITY_DIM, QUALITY_FEATURE_NAMES, ContractError

FEATURE_NAMES = QUALITY_FEATURE_NAMES
SHARPNESS_EPS = 1e-6
CLIP_LOW = 0.02
CLIP_HIGH = 0.98
BLOCK = 8


def to_gray(images: np.ndarray) -> np.ndarray:
    """uint8 [N,H,W,3] -> float64 gray [N,H,W] in [0,1]."""

    if images.ndim == 3:
        images = images[None]
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ContractError("Expected RGB images [N, H, W, 3].")
    if images.dtype != np.uint8:
        raise ContractError("Quality features require raw uint8 RGB images.")
    x = images.astype(np.float64) / 255.0
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def _pad(g: np.ndarray) -> np.ndarray:
    return np.pad(g, ((0, 0), (1, 1), (1, 1)), mode="symmetric")


def laplacian3x3(g: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian [[0,1,0],[1,-4,1],[0,1,0]]."""

    p = _pad(g)
    return p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * g


def median3x3(g: np.ndarray) -> np.ndarray:
    p = _pad(g)
    h, w = g.shape[1:]
    stack = np.stack([p[:, i:i + h, j:j + w] for i in range(3) for j in range(3)], axis=0)
    return np.partition(stack, 4, axis=0)[4]


def blockiness(g: np.ndarray) -> np.ndarray:
    dh = np.abs(np.diff(g, axis=2))  # [N, H, W-1]; column j compares j and j+1
    dv = np.abs(np.diff(g, axis=1))  # [N, H-1, W]
    bh = (np.arange(dh.shape[2]) + 1) % BLOCK == 0
    bv = (np.arange(dv.shape[1]) + 1) % BLOCK == 0
    boundary = np.concatenate([dh[:, :, bh].reshape(len(g), -1), dv[:, bv, :].reshape(len(g), -1)], axis=1)
    inner = np.concatenate([dh[:, :, ~bh].reshape(len(g), -1), dv[:, ~bv, :].reshape(len(g), -1)], axis=1)
    return boundary.mean(axis=1) - inner.mean(axis=1)


def _features_batch(images: np.ndarray) -> np.ndarray:
    g = to_gray(images)
    n = len(g)
    flat = g.reshape(n, -1)
    out = np.empty((n, QUALITY_DIM), dtype=np.float64)
    out[:, 0] = flat.mean(axis=1)
    out[:, 1] = flat.std(axis=1)
    out[:, 2] = np.log(laplacian3x3(g).reshape(n, -1).var(axis=1) + SHARPNESS_EPS)
    out[:, 3] = np.median(np.abs(g - median3x3(g)).reshape(n, -1), axis=1)
    out[:, 4] = np.mean((flat <= CLIP_LOW) | (flat >= CLIP_HIGH), axis=1)
    out[:, 5] = blockiness(g)
    return out


def compute_quality_features(images: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    """Return float32 [N, 6] quality features."""

    if images.ndim == 3:
        images = images[None]
    chunks = [_features_batch(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]
    out = np.concatenate(chunks, axis=0).astype(np.float32) if chunks else np.zeros((0, QUALITY_DIM), np.float32)
    if not np.isfinite(out).all():
        raise ContractError("Non-finite quality feature produced.")
    return out
