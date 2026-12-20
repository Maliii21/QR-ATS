import pytest

from src.protocol import create_lock, require_lock


def _setup(tmp_path):
    art, fit = tmp_path / "artifacts", tmp_path / "fitted"
    (art / "logits").mkdir(parents=True)
    (art / "quality").mkdir()
    (art / "logits" / "calib_seed_42.npz").write_bytes(b"logits")
    (art / "quality" / "calib_quality.npz").write_bytes(b"quality")
    (fit / "seed_42" / "fold_noise").mkdir(parents=True)
    (fit / "seed_42" / "fold_noise" / "QRATS.pt").write_bytes(b"model")
    return art, fit


def test_test_access_requires_lock(tmp_path):
    with pytest.raises(PermissionError):
        require_lock(tmp_path / "missing.json")


def test_lock_detects_changes(tmp_path):
    art, fit = _setup(tmp_path)
    lock_path = tmp_path / "lock.json"
    create_lock(art, fit, lock_path)
    assert require_lock(lock_path)["files"]
    (fit / "seed_42" / "fold_noise" / "QRATS.pt").write_bytes(b"retuned after looking at test")
    with pytest.raises(PermissionError):
        require_lock(lock_path)


def test_lock_needs_fitted_models(tmp_path):
    art, fit = _setup(tmp_path)
    (fit / "seed_42" / "fold_noise" / "QRATS.pt").unlink()
    with pytest.raises(RuntimeError):
        create_lock(art, fit, tmp_path / "lock.json")
