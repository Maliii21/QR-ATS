"""Protocol lock (gate G3): official test data is unreachable until locked.

``scripts/lock_protocol.py`` hashes every file that defines the experiment
(split manifest, configs, fit/dev caches, fitted calibrators, tuning log).
Any code that touches official test data calls ``require_lock()``, which
re-hashes those files and refuses if anything changed.
"""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
from pathlib import Path

from src.cache_io import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCK_PATH = PROJECT_ROOT / "results" / "protocol_lock.json"
DEFAULT_ARTIFACTS = PROJECT_ROOT / "artifacts"
DEFAULT_FITTED = PROJECT_ROOT / "fitted_models"


def _locked_files(artifacts: Path, fitted: Path) -> list[Path]:
    files = [PROJECT_ROOT / "manifests" / "split_ids.csv"]
    files += sorted((PROJECT_ROOT / "configs").glob("*.yaml"))
    files += sorted((artifacts / "quality").glob("calib_quality.npz"))
    files += sorted((artifacts / "logits").glob("calib_seed_*.npz"))
    files += sorted(p for p in fitted.rglob("*") if p.is_file())
    tuning = PROJECT_ROOT / "results" / "tuning_log.csv"
    if tuning.exists():
        files.append(tuning)
    return files


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def create_lock(artifacts=DEFAULT_ARTIFACTS, fitted=DEFAULT_FITTED,
                lock_path=DEFAULT_LOCK_PATH, note: str = "") -> dict:
    artifacts, fitted, lock_path = Path(artifacts), Path(fitted), Path(lock_path)
    if not any(fitted.rglob("*.pt")):
        raise RuntimeError("No fitted calibrators found; train them before locking.")
    if not list((artifacts / "logits").glob("calib_seed_*.npz")):
        raise RuntimeError("No calibration logit caches found.")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        commit = ""
    lock = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": commit,
        "note": note,
        "artifacts_root": str(artifacts.resolve()),
        "fitted_root": str(fitted.resolve()),
        "files": {_rel(p): sha256_file(p) for p in _locked_files(artifacts, fitted)},
    }
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return lock


def require_lock(lock_path=DEFAULT_LOCK_PATH) -> dict:
    """Raise PermissionError unless the protocol lock exists and still matches."""

    lock_path = Path(lock_path)
    if not lock_path.exists():
        raise PermissionError(
            "Official test access is disabled: run scripts/lock_protocol.py first (gate G3)."
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    current = {_rel(p): sha256_file(p)
               for p in _locked_files(Path(lock["artifacts_root"]), Path(lock["fitted_root"]))}
    if current != lock["files"]:
        changed = sorted(set(current.items()) ^ set(lock["files"].items()))
        raise PermissionError(
            f"Protocol lock mismatch ({len(changed)} differences, e.g. {changed[:3]}). "
            "Fit artifacts changed after locking; test access refused."
        )
    return lock
