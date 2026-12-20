import numpy as np
import pytest
from scipy import ndimage

from src.contracts import ContractError
from src.corruptions import corrupt_image, corruption_seed
from src.quality import (
    FEATURE_NAMES,
    compute_quality_features,
    laplacian3x3,
    median3x3,
    to_gray,
)


def _natural(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:32, 0:32]
    base = 120 + 60 * np.sin(xx / 3.0) * np.cos(yy / 5.0)
    img = np.stack([base, base * 0.9, base * 0.8], -1) + rng.normal(0, 3, (32, 32, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_order_matches_contract():
    assert FEATURE_NAMES == ("brightness", "contrast", "sharpness", "noise", "clipping", "blockiness")


def test_shape_dtype_finite_deterministic():
    imgs = np.stack([_natural(i) for i in range(5)])
    q1 = compute_quality_features(imgs, batch_size=2)
    q2 = compute_quality_features(imgs)
    assert q1.shape == (5, 6) and q1.dtype == np.float32
    assert np.isfinite(q1).all() and np.array_equal(q1, q2)


def test_constant_image():
    img = np.full((1, 32, 32, 3), 128, np.uint8)
    q = compute_quality_features(img)[0]
    assert q[0] == pytest.approx(128 / 255, abs=1e-6)
    assert q[1] == pytest.approx(0, abs=1e-7)
    assert q[2] == pytest.approx(np.log(1e-6), abs=1e-4)
    assert q[3] == pytest.approx(0, abs=1e-7)
    assert q[4] == 0
    assert q[5] == pytest.approx(0, abs=1e-7)


def test_filters_match_scipy():
    g = to_gray(np.stack([_natural(1), _natural(2)]))
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
    for i in range(2):
        assert np.allclose(laplacian3x3(g)[i], ndimage.convolve(g[i], kernel, mode="reflect"))
        assert np.allclose(median3x3(g)[i], ndimage.median_filter(g[i], size=3, mode="reflect"))


def test_blur_lowers_sharpness_noise_raises_noise():
    img = _natural(4)
    q0 = compute_quality_features(img)[0]
    blurred = corrupt_image(img, "defocus_blur", 5, corruption_seed("calibrator_fit", "train:00000", "defocus_blur", 5))
    noisy = corrupt_image(img, "impulse_noise", 5, corruption_seed("calibrator_fit", "train:00000", "impulse_noise", 5))
    assert compute_quality_features(blurred)[0][2] < q0[2]
    assert compute_quality_features(noisy)[0][3] > q0[3]


def test_clipping_and_contrast():
    img = _natural(5)
    clipped = img.copy()
    clipped[:16] = 255
    assert compute_quality_features(clipped)[0][4] >= 0.5
    low = corrupt_image(img, "contrast", 5, 1)
    assert compute_quality_features(low)[0][1] < compute_quality_features(img)[0][1]


def test_blockiness_detects_8px_grid():
    img = np.zeros((32, 32, 3), np.uint8)
    for b in range(4):
        img[:, b * 8:(b + 1) * 8] = 40 + 50 * b
    q = compute_quality_features(img)[0]
    assert q[5] > 0.05  # 50/255 jump on half the boundary diffs


def test_rejects_normalised_input():
    with pytest.raises(ContractError):
        compute_quality_features(np.zeros((2, 32, 32, 3), np.float32))
