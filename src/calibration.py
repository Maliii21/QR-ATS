"""QR-ATS: quality-residual adaptive temperature scaling (Student 3).

T(x) = 0.1 + 9.9 * sigmoid(a(l) + delta),   delta = 2 * tanh(b(l, q))
p_cal = softmax(z / T(x))

l (13): 10 sorted mean-centred logits, top-2 gap, max prob, entropy
q (6) : image-quality features from src.quality
Both are standardised with fit-row statistics only and clipped to [-5, 5].
Because T > 0 for every image, argmax(p_cal) == argmax(z).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from src.contracts import LOGIT_DIM, LOGIT_SUMMARY_DIM, QUALITY_DIM, ContractError

T_MIN, T_RANGE = 0.1, 9.9
INIT_BIAS = math.log(0.9 / 9.0)  # sigmoid(INIT_BIAS) = 0.9/9.9 -> T = 1
STD_FLOOR = 1e-6
CLIP = 5.0


# ------------------------------------------------------------------
# Features
# ------------------------------------------------------------------

def logit_summary(z: torch.Tensor) -> torch.Tensor:
    """[B,10] raw logits -> [B,13] logit-summary features l."""

    if z.ndim != 2 or z.shape[1] != LOGIT_DIM:
        raise ContractError("Expected logits of shape [B, 10].")
    sorted_z, _ = torch.sort(z, dim=1, descending=True)
    centred = sorted_z - z.mean(dim=1, keepdim=True)
    gap = sorted_z[:, :1] - sorted_z[:, 1:2]
    logp = torch.log_softmax(z, dim=1)
    p = logp.exp()
    maxp = p.max(dim=1, keepdim=True).values
    entropy = -(p * logp).sum(dim=1, keepdim=True)
    return torch.cat([centred, gap, maxp, entropy], dim=1)


def margin_feature(z: torch.Tensor) -> torch.Tensor:
    """Top-1 minus top-2 logit, [B,1] (used by the B5 margin proxy)."""

    top2 = torch.topk(z, 2, dim=1).values
    return top2[:, :1] - top2[:, 1:2]


class Standardizer:
    """Fit-row mean / population std; std < 1e-6 -> 1; clip to [-5, 5]."""

    def __init__(self, mean=None, scale=None):
        self.mean = None if mean is None else np.asarray(mean, np.float64)
        self.scale = None if scale is None else np.asarray(scale, np.float64)

    def fit(self, x: np.ndarray, weights: np.ndarray | None = None) -> "Standardizer":
        x = np.asarray(x, np.float64)
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale = np.where(std < STD_FLOOR, 1.0, std)
        return self

    def transform(self, x) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("Standardizer is not fitted.")
        out = (np.asarray(x, np.float64) - self.mean) / self.scale
        return np.clip(out, -CLIP, CLIP).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["mean"], d["scale"])


def make_inputs(z: np.ndarray, q: np.ndarray, l_scaler: Standardizer, q_scaler: Standardizer,
                device="cpu"):
    """Raw logits + raw q -> (z, l_std, q_std) tensors. Only l and q are inputs."""

    zt = torch.as_tensor(np.asarray(z, np.float32), device=device)
    l_raw = logit_summary(zt).cpu().numpy()
    lt = torch.as_tensor(l_scaler.transform(l_raw), device=device)
    qt = torch.as_tensor(q_scaler.transform(q), device=device)
    return zt, lt, qt


# ------------------------------------------------------------------
# Modules
# ------------------------------------------------------------------

def temperature_from_score(score: torch.Tensor) -> torch.Tensor:
    return T_MIN + T_RANGE * torch.sigmoid(score)


class ScoreMLP(nn.Module):
    """in -> hidden -> 1 (ReLU). Final layer starts at weights 0, bias ``bias``."""

    def __init__(self, in_dim: int, hidden: int, bias: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, bias)

    def forward(self, x):
        return self.net(x).squeeze(1)


class ResidualTemperature(nn.Module):
    """Base a(l) plus bounded residual delta = 2 tanh(b(inputs)).

    residual_input: "lq" (QR-ATS, A2: 19 -> 16 -> 1) or "l" (B4: 13 -> 22 -> 1).
    With use_residual=False this is A3 (base only).
    """

    def __init__(self, residual_input: str = "lq", residual_hidden: int = 16,
                 base_hidden: int = 32, use_residual: bool = True):
        super().__init__()
        self.residual_input = residual_input
        self.use_residual = use_residual
        self.base = ScoreMLP(LOGIT_SUMMARY_DIM, base_hidden, bias=INIT_BIAS)
        in_dim = LOGIT_SUMMARY_DIM + (QUALITY_DIM if residual_input == "lq" else 0)
        self.residual = ScoreMLP(in_dim, residual_hidden, bias=0.0) if use_residual else None
        if self.residual is not None:
            nn.init.zeros_(self.residual.net[2].bias)

    def delta(self, l, q):
        if self.residual is None:
            return torch.zeros(len(l), device=l.device)
        x = torch.cat([l, q], dim=1) if self.residual_input == "lq" else l
        return 2.0 * torch.tanh(self.residual(x))

    def forward(self, l, q):
        d = self.delta(l, q)
        return temperature_from_score(self.base(l) + d), d


class DirectTemperature(nn.Module):
    """T = 0.1 + 9.9 sigmoid(MLP(input)). Used by B3 (l), A1 (q), B5-proxy (margin)."""

    def __init__(self, input_kind: str, in_dim: int, hidden: int):
        super().__init__()
        self.input_kind = input_kind
        self.mlp = ScoreMLP(in_dim, hidden, bias=INIT_BIAS)

    def forward(self, l, q=None):
        if self.input_kind == "l":
            x = l
        elif self.input_kind == "q":
            x = q
        else:  # "m": standardised top-2 logit gap (column 10 of l)
            x = l[:, 10:11]
        return temperature_from_score(self.mlp(x)), torch.zeros(len(x), device=x.device)


class ScalarTemperature(nn.Module):
    """Single bounded temperature (B1 clean TS, B2 pooled TS). Starts at T = 1."""

    def __init__(self):
        super().__init__()
        self.score = nn.Parameter(torch.tensor(INIT_BIAS))

    def forward(self, l, q=None):
        t = temperature_from_score(self.score).expand(len(l))
        return t, torch.zeros(len(l), device=l.device)


class IdentityTemperature(nn.Module):
    """B0: T = 1."""

    def forward(self, l, q=None):
        return torch.ones(len(l), device=l.device), torch.zeros(len(l), device=l.device)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


# ------------------------------------------------------------------
# Probabilities and losses
# ------------------------------------------------------------------

def calibrated_log_probs(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    if torch.any(t <= 0):
        raise ContractError("Temperature must be positive.")
    return torch.log_softmax(z / t.unsqueeze(1), dim=1)


def per_example_nll(z, t, y):
    return -calibrated_log_probs(z, t).gather(1, y.unsqueeze(1)).squeeze(1)


def condition_weights(corruption_types, families, severities, clean_weight: float = 0.2) -> np.ndarray:
    """Clean rows share ``clean_weight``; each present corruption family shares
    (1 - clean_weight) equally; types within a family and severities within a
    type share equally. Returns weights summing to 1."""

    types = np.asarray(corruption_types).astype(str)
    fams = np.asarray(families).astype(str)
    sev = np.asarray(severities).astype(np.int64)
    w = np.zeros(len(types), np.float64)
    clean = types == "clean"
    corrupt_fams = sorted(set(fams[~clean]))
    if clean.any():
        w[clean] = (clean_weight if corrupt_fams else 1.0) / clean.sum()
    if corrupt_fams:
        fam_w = (1.0 - (clean_weight if clean.any() else 0.0)) / len(corrupt_fams)
        for fam in corrupt_fams:
            fam_types = sorted(set(types[fams == fam]))
            for t in fam_types:
                tmask = types == t
                sevs = sorted(set(sev[tmask]))
                for s in sevs:
                    m = tmask & (sev == s)
                    w[m] = fam_w / len(fam_types) / len(sevs) / m.sum()
    return w / w.sum()
