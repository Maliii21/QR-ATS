import numpy as np
import pytest

from src.contracts import CORRUPTION_TO_FAMILY, ContractError
from src.corruptions import (
    CORRUPTION_TYPES,
    build_assignment,
    corrupt_image,
    corruption_seed,
    load_cifar10c_block,
)


def _image(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 216, size=(32, 32, 3), dtype=np.uint8)
    base[8:24, 8:24] = 230  # an edge structure
    return base


def test_registry_has_15_types():
    assert len(CORRUPTION_TYPES) == 15
    assert set(CORRUPTION_TYPES) == set(CORRUPTION_TO_FAMILY) - {"clean"}


@pytest.mark.parametrize("ctype", CORRUPTION_TYPES)
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_each_corruption_valid_and_deterministic(ctype, severity):
    img = _image()
    seed = corruption_seed("calibrator_fit", "train:00001", ctype, severity)
    a = corrupt_image(img, ctype, severity, seed)
    b = corrupt_image(img, ctype, severity, seed)
    assert a.shape == (32, 32, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)


@pytest.mark.parametrize("ctype", ["gaussian_noise", "defocus_blur", "contrast", "fog", "jpeg_compression"])
def test_severity_increases_distortion(ctype):
    img = _image(3)
    err = []
    for s in (1, 5):
        out = corrupt_image(img, ctype, s, corruption_seed("calibrator_fit", "train:00002", ctype, s))
        err.append(np.abs(out.astype(float) - img).mean())
    assert err[1] > err[0]


def test_clean_is_identity_and_bad_inputs_rejected():
    img = _image()
    assert np.array_equal(corrupt_image(img, "clean", 0, 1), img)
    with pytest.raises(ContractError):
        corrupt_image(img, "clean", 1, 1)
    with pytest.raises(ContractError):
        corrupt_image(img, "speckle_noise", 1, 1)
    with pytest.raises(ContractError):
        corrupt_image(img, "fog", 6, 1)
    with pytest.raises(ContractError):
        corrupt_image(img.astype(np.float32), "fog", 1, 1)


def test_seed_depends_on_full_key():
    s = corruption_seed("calibrator_fit", "train:00001", "fog", 1)
    assert s != corruption_seed("calibrator_dev", "train:00001", "fog", 1)
    assert s != corruption_seed("calibrator_fit", "train:00002", "fog", 1)
    assert s != corruption_seed("calibrator_fit", "train:00001", "fog", 2)
    assert s == corruption_seed("calibrator_fit", "train:00001", "fog", 1)


def _fake_manifest():
    rows = []
    idx = 0
    for split, per_class in (("calibrator_fit", 10), ("calibrator_dev", 5), ("classifier_train", 3)):
        for label in range(10):
            for _ in range(per_class):
                rows.append({"source_id": f"train:{idx:05d}", "split": split, "label": label})
                idx += 1
    return rows


def test_assignment_counts_and_balance():
    rows = build_assignment(_fake_manifest())
    # (100 fit + 50 dev images) x (1 clean + 15 types)
    assert len(rows) == 150 * 16
    assert all(r["split"] in ("calibrator_fit", "calibrator_dev") for r in rows)
    keys = {(r["source_id"], r["corruption_type"], r["severity"]) for r in rows}
    assert len(keys) == len(rows)
    for ctype in CORRUPTION_TYPES:
        sub = [r for r in rows if r["corruption_type"] == ctype and r["split"] == "calibrator_fit"]
        assert len(sub) == 100
        counts = np.bincount([r["severity"] for r in sub], minlength=6)[1:]
        assert counts.tolist() == [20] * 5
        assert all(r["family"] == CORRUPTION_TO_FAMILY[ctype] for r in sub)
    assert rows == build_assignment(_fake_manifest())


def test_assignment_refuses_other_splits():
    with pytest.raises(ContractError):
        build_assignment(_fake_manifest(), splits=("classifier_train",))


def test_cifar10c_loader_checks_alignment(tmp_path):
    labels = np.tile(np.arange(10), 1000).astype(np.int64)
    np.save(tmp_path / "labels.npy", np.tile(labels, 5).astype(np.uint8))
    arr = np.zeros((50000, 32, 32, 3), dtype=np.uint8)
    arr[20000:30000] = 7
    np.save(tmp_path / "fog.npy", arr)
    block = load_cifar10c_block(tmp_path, "fog", 3, labels)
    assert block.shape == (10000, 32, 32, 3) and (block == 7).all()
    with pytest.raises(ContractError):
        load_cifar10c_block(tmp_path, "fog", 3, labels[::-1])
