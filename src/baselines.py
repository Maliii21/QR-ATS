"""Method registry: proposed QR-ATS, baselines B0-B5 and ablations A1-A3.

| Name  | What it is                                         | Params |
|-------|----------------------------------------------------|--------|
| B0    | raw logits, T = 1                                  | 0      |
| B1    | scalar TS, LBFGS, clean fit rows only              | 1      |
| B2    | scalar TS, LBFGS, weighted clean + seen families   | 1      |
| B3    | PTS-style adaptive T from l, 13 -> 54 -> 1         | 811    |
| B4    | matched residual from l only (13 -> 22 -> 1)       | 812    |
| B5    | SMART PROXY: adaptive T from the top-2 margin only | 49     |
| A1    | quality-only adaptive T, 6 -> 102 -> 1             | 817    |
| A2    | QR-ATS architecture with shuffled q vectors        | 818    |
| A3    | stage-1 base only (no residual)                    | 481    |
| QRATS | base + joint residual on [l, q] (19 -> 16 -> 1)    | 818    |

B3 is "PTS-style" (Tomani et al., 2022) adapted to our features; it is not an
exact reproduction. B5 is NOT the authors' SMART code: it is the margin-only
scaling proxy allowed by the methodology and must be reported as a proxy.
"""

from __future__ import annotations

import torch

from src.calibration import (
    DirectTemperature,
    IdentityTemperature,
    ResidualTemperature,
    ScalarTemperature,
)

METHODS = ("B0", "B1", "B2", "B3", "B4", "B5", "A1", "A2", "A3", "QRATS")

METHOD_LABELS = {
    "B0": "B0 raw",
    "B1": "B1 clean TS",
    "B2": "B2 pooled TS",
    "B3": "B3 PTS-style (logits)",
    "B4": "B4 matched residual (logits)",
    "B5": "B5 margin-only (SMART proxy)",
    "A1": "A1 quality only",
    "A2": "A2 shuffled quality",
    "A3": "A3 no residual",
    "QRATS": "QR-ATS (proposed)",
}

# How each method uses quality features at inference.
USES_QUALITY = {"A1": "real", "A2": "shuffled", "QRATS": "real"}


def build_model(spec: dict) -> torch.nn.Module:
    kind = spec["class"]
    kwargs = spec.get("kwargs", {})
    if kind == "IdentityTemperature":
        return IdentityTemperature()
    if kind == "ScalarTemperature":
        return ScalarTemperature()
    if kind == "DirectTemperature":
        return DirectTemperature(**kwargs)
    if kind == "ResidualTemperature":
        return ResidualTemperature(**kwargs)
    raise ValueError(f"Unknown model class {kind}")


def method_spec(method: str, cfg: dict) -> dict:
    """Architecture spec for a method (hidden sizes come from configs/calibration.yaml)."""

    arch = cfg["architecture"]
    base_h = arch["base_hidden"]
    specs = {
        "B0": {"class": "IdentityTemperature"},
        "B1": {"class": "ScalarTemperature"},
        "B2": {"class": "ScalarTemperature"},
        "B3": {"class": "DirectTemperature", "kwargs": {"input_kind": "l", "in_dim": 13, "hidden": arch["b3_hidden"]}},
        "B5": {"class": "DirectTemperature", "kwargs": {"input_kind": "m", "in_dim": 1, "hidden": arch["b5_hidden"]}},
        "A1": {"class": "DirectTemperature", "kwargs": {"input_kind": "q", "in_dim": 6, "hidden": arch["a1_hidden"]}},
        "B4": {"class": "ResidualTemperature", "kwargs": {"residual_input": "l", "residual_hidden": arch["b4_residual_hidden"], "base_hidden": base_h}},
        "A2": {"class": "ResidualTemperature", "kwargs": {"residual_input": "lq", "residual_hidden": arch["residual_hidden"], "base_hidden": base_h}},
        "QRATS": {"class": "ResidualTemperature", "kwargs": {"residual_input": "lq", "residual_hidden": arch["residual_hidden"], "base_hidden": base_h}},
        "A3": {"class": "ResidualTemperature", "kwargs": {"residual_input": "lq", "residual_hidden": arch["residual_hidden"], "base_hidden": base_h, "use_residual": False}},
    }
    return {"method": method, **specs[method]}
