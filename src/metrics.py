"""Calibration metrics (Student 4). Pure NumPy, independent of the training code.

Conventions (fixed before testing)
- NLL: -mean log p(y), computed from log-probabilities (stable log-softmax).
- ECE: 15 equal-width confidence bins on [0, 1]. Bin k holds confidences in
  (k/15, (k+1)/15]; confidence 0 goes to bin 0. Empty bins contribute 0.
  ECE = sum_k (n_k / N) * |acc_k - conf_k|, confidence = max probability.
- Brier: mean over examples of sum_k (p_k - 1[y = k])^2 (range 0-2).
- Accuracy: mean 1[argmax p = y].
"""

from __future__ import annotations

import numpy as np

N_BINS = 15


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    m = z.max(axis=1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=1, keepdims=True))


def nll_per_example(log_probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.asarray(log_probs, np.float64)[np.arange(len(y)), np.asarray(y)]


def nll(log_probs, y) -> float:
    return float(nll_per_example(log_probs, y).mean())


def brier(probs, y) -> float:
    probs = np.asarray(probs, np.float64)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), np.asarray(y)] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def accuracy(probs, y) -> float:
    return float((np.asarray(probs).argmax(axis=1) == np.asarray(y)).mean())


def bin_index(conf: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    return np.clip(np.ceil(np.asarray(conf, np.float64) * n_bins).astype(int) - 1, 0, n_bins - 1)


def reliability_bins(probs, y, n_bins: int = N_BINS):
    """Return (counts, mean_confidence, accuracy) per bin; NaN for empty bins."""

    probs = np.asarray(probs, np.float64)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y)).astype(np.float64)
    idx = bin_index(conf, n_bins)
    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sum_conf = np.bincount(idx, weights=conf, minlength=n_bins)
    sum_acc = np.bincount(idx, weights=correct, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts, sum_conf / counts, sum_acc / counts


def ece(probs, y, n_bins: int = N_BINS) -> float:
    counts, conf, acc = reliability_bins(probs, y, n_bins)
    nonempty = counts > 0
    return float(np.sum(counts[nonempty] / counts.sum() * np.abs(acc[nonempty] - conf[nonempty])))


def all_metrics(log_probs, y) -> dict:
    probs = np.exp(log_probs)
    return {"nll": nll(log_probs, y), "ece": ece(probs, y), "brier": brier(probs, y),
            "accuracy": accuracy(probs, y)}


def paired_bootstrap(contrib: np.ndarray, n_boot: int = 2000, seed: int = 2026, alpha: float = 0.05):
    """Bootstrap over original test IDs.

    ``contrib[i]`` is image i's total contribution to the statistic, so the
    statistic equals contrib.mean(). Each replicate resamples all N IDs with
    replacement (the same IDs for every condition and seed, which preserves
    pairing). Returns (estimate, lower, upper, replicates).
    """

    contrib = np.asarray(contrib, np.float64)
    n = len(contrib)
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        reps[b] = contrib[rng.integers(0, n, n)].mean()
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(contrib.mean()), float(lo), float(hi), reps
