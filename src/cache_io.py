"""Keyed NumPy caches shared by S2 (quality), S1/S2 (logits), S3 and S4.

Every cache is one ``.npz`` file with these arrays (one row per example):

    source_ids        str   e.g. "train:01234" or "test:00042"
    splits            str   calibrator_fit / calibrator_dev / test
    labels            int64 0-9 (metadata only, never a calibrator input)
    corruption_types  str   "clean" or a registered corruption
    families          str   clean / noise / blur / weather / digital
    severities        int64 0 for clean, 1-5 otherwise
    <values_name>     float32 [N, D]  ("quality" D=6, "logits" D=10, "images" uint8)

Rows are joined by the key (source_id, corruption_type, severity),
never by row position.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import (
    CORRUPTION_TO_FAMILY,
    NUM_CLASSES,
    SPLIT_COUNTS,
    ContractError,
)

META_FIELDS = (
    "source_ids",
    "splits",
    "labels",
    "corruption_types",
    "families",
    "severities",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_keys(source_ids, corruption_types, severities) -> np.ndarray:
    """Vectorised string keys 'source_id|type|severity'."""

    frame = pd.DataFrame({
        "s": np.asarray(source_ids).astype(str),
        "t": np.asarray(corruption_types).astype(str),
        "v": np.asarray(severities).astype(np.int64).astype(str),
    })
    return (frame["s"] + "|" + frame["t"] + "|" + frame["v"]).to_numpy()


def validate_meta(cache: dict) -> None:
    """Check metadata arrays of a cache (vectorised)."""

    n = len(cache["source_ids"])
    for field in META_FIELDS:
        if field not in cache:
            raise ContractError(f"Cache is missing '{field}'.")
        if len(cache[field]) != n:
            raise ContractError(f"Length mismatch in '{field}'.")

    labels = np.asarray(cache["labels"])
    if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ContractError("Invalid labels in cache.")

    splits = set(np.unique(cache["splits"]).tolist())
    if not splits <= set(SPLIT_COUNTS):
        raise ContractError(f"Unknown splits: {splits - set(SPLIT_COUNTS)}")

    types = np.asarray(cache["corruption_types"]).astype(str)
    fams = np.asarray(cache["families"]).astype(str)
    sev = np.asarray(cache["severities"]).astype(np.int64)
    unknown = set(np.unique(types)) - set(CORRUPTION_TO_FAMILY)
    if unknown:
        raise ContractError(f"Unknown corruption types: {unknown}")
    expected_fam = np.vectorize(CORRUPTION_TO_FAMILY.get)(types)
    if not np.array_equal(expected_fam, fams):
        raise ContractError("Family does not match corruption type.")
    clean = types == "clean"
    if np.any(sev[clean] != 0) or np.any((sev[~clean] < 1) | (sev[~clean] > 5)):
        raise ContractError("Invalid severities.")

    sids = np.asarray(cache["source_ids"]).astype(str)
    origin = np.char.partition(sids, ":")[:, 0]
    split_arr = np.asarray(cache["splits"]).astype(str)
    if np.any((origin == "test") != (split_arr == "test")):
        raise ContractError("Test/train origin does not match split.")

    keys = make_keys(sids, types, sev)
    if len(np.unique(keys)) != n:
        raise ContractError("Duplicate example keys in cache.")


def save_cache(path, meta: dict, values_name: str, values: np.ndarray,
               extra: dict | None = None) -> str:
    """Save a keyed cache and a JSON sidecar with its SHA256."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {field: np.asarray(meta[field]) for field in META_FIELDS}
    cache["source_ids"] = cache["source_ids"].astype(str)
    cache["splits"] = cache["splits"].astype(str)
    cache["corruption_types"] = cache["corruption_types"].astype(str)
    cache["families"] = cache["families"].astype(str)
    cache["labels"] = cache["labels"].astype(np.int64)
    cache["severities"] = cache["severities"].astype(np.int64)
    validate_meta(cache)
    if len(values) != len(cache["source_ids"]):
        raise ContractError("Values do not match metadata length.")
    if values.dtype != np.uint8 and not np.isfinite(values).all():
        raise ContractError(f"Non-finite values in '{values_name}'.")
    cache[values_name] = values
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **cache)
    tmp.replace(path)
    digest = sha256_file(path)
    sidecar = {
        "file": path.name,
        "sha256": digest,
        "rows": int(len(values)),
        "values_name": values_name,
        "values_shape": list(values.shape),
        "values_dtype": str(values.dtype),
    }
    if extra:
        sidecar.update(extra)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return digest


def load_cache(path, values_name: str) -> dict:
    """Load and validate a keyed cache."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        cache = {name: data[name] for name in data.files}
    if values_name not in cache:
        raise ContractError(f"{path} has no '{values_name}' array.")
    validate_meta(cache)
    values = cache[values_name]
    if values.dtype != np.uint8 and not np.isfinite(values).all():
        raise ContractError(f"Non-finite values in {path}.")
    cache["keys"] = make_keys(cache["source_ids"], cache["corruption_types"], cache["severities"])
    return cache


def align_to(reference: dict, other: dict) -> np.ndarray:
    """Return indices into ``other`` that reorder it to ``reference`` keys.

    Rejects missing keys and metadata mismatches (label, split, family).
    """

    index = pd.Index(other["keys"])
    if not index.is_unique:
        raise ContractError("Duplicate keys in cache being aligned.")
    pos = index.get_indexer(reference["keys"])
    if np.any(pos < 0):
        raise ContractError(f"{int(np.sum(pos < 0))} keys missing during alignment.")
    for field in ("labels", "splits", "families"):
        if not np.array_equal(np.asarray(reference[field]), np.asarray(other[field])[pos]):
            raise ContractError(f"Metadata mismatch while aligning: {field}")
    return pos


def subset(cache: dict, mask: np.ndarray) -> dict:
    """Row subset of a cache (all per-row arrays)."""

    n = len(cache["source_ids"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in cache.items()}
