"""CIFAR-specific corruption functions and the official CIFAR-10-C loader.

Attribution
-----------
The 15 corruption functions and their CIFAR severity parameters are adapted
from Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to
Common Corruptions and Perturbations" (ICLR 2019), file
``ImageNet-C/create_c/make_cifar_c.py`` in https://github.com/hendrycks/robustness
(Apache-2.0). Frost overlay images come from the ``imagecorruptions`` package
(Michaelis et al. 2019, Apache-2.0), which redistributes the same frost files.

Documented deviations from the reference code (see docs/corruptions_quality.md)
1. Every function takes an explicit ``np.random.Generator`` instead of the
   global NumPy RNG, so each image is reproducible from its key.
2. ``motion_blur`` and the motion streaks in ``snow`` used ImageMagick (Wand).
   We use the NumPy re-implementation of ImageMagick's motion blur from
   ``imagecorruptions``. Outputs are close but not bit-identical.
3. ``skimage.filters.gaussian`` is replaced by the equivalent
   ``scipy.ndimage.gaussian_filter`` call (same sigma, mode and truncate).
4. HSV conversion in ``brightness`` uses matplotlib instead of skimage.
These functions are used ONLY to build calibrator fit/dev images from
training-source IDs. Final evaluation uses the published CIFAR-10-C arrays.
"""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import zoom as scizoom

from src.contracts import CORRUPTION_FAMILIES, CORRUPTION_TO_FAMILY, ContractError

CORRUPTION_TYPES = tuple(t for fam, ts in CORRUPTION_FAMILIES.items() if fam != "clean" for t in ts)
FAMILIES = tuple(f for f in CORRUPTION_FAMILIES if f != "clean")
SEVERITIES = (1, 2, 3, 4, 5)
CORRUPTION_BASE_SEED = 2026
CODE_VERSION = "qr-ats-cifar-c-adapted-v1 (hendrycks/robustness make_cifar_c.py)"


# ------------------------------------------------------------------
# Deterministic per-image seed
# ------------------------------------------------------------------

def corruption_seed(split: str, source_id: str, corruption_type: str, severity: int,
                    base_seed: int = CORRUPTION_BASE_SEED) -> int:
    """64-bit seed from (base, split, source_id, type, severity)."""

    text = f"{base_seed}|{split}|{source_id}|{corruption_type}|{int(severity)}"
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


# ------------------------------------------------------------------
# Helpers (adapted)
# ------------------------------------------------------------------

def _gaussian(x: np.ndarray, sigma: float, multichannel: bool, mode="nearest", truncate=4.0):
    if sigma == 0:
        return x.astype(np.float64)
    s = (sigma, sigma, 0) if multichannel else sigma
    return gaussian_filter(x.astype(np.float64), sigma=s, mode=mode, truncate=truncate)


def disk(radius, alias_blur=0.1, dtype=np.float32):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased_disk = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=dtype)
    aliased_disk /= np.sum(aliased_disk)
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


def clipped_zoom(img, zoom_factor):
    h = img.shape[0]
    ch = int(np.ceil(h / zoom_factor))
    top = (h - ch) // 2
    img = scizoom(img[top:top + ch, top:top + ch], (zoom_factor, zoom_factor, 1), order=1)
    trim_top = (img.shape[0] - h) // 2
    return img[trim_top:trim_top + h, trim_top:trim_top + h]


def plasma_fractal(rng, mapsize=32, wibbledecay=3):
    assert mapsize & (mapsize - 1) == 0
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        size = maparray.shape[0]
        drgrid = maparray[stepsize // 2:size:stepsize, stepsize // 2:size:stepsize]
        ulgrid = maparray[0:size:stepsize, 0:size:stepsize]
        ltsum = drgrid + np.roll(drgrid, 1, axis=0) + ulgrid + np.roll(ulgrid, -1, axis=1)
        maparray[0:size:stepsize, stepsize // 2:size:stepsize] = wibbledmean(ltsum)
        ttsum = drgrid + np.roll(drgrid, 1, axis=1) + ulgrid + np.roll(ulgrid, -1, axis=0)
        maparray[stepsize // 2:size:stepsize, 0:size:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay

    maparray -= maparray.min()
    return maparray / maparray.max()


# --- NumPy motion blur emulating ImageMagick (from imagecorruptions, Apache-2.0)

def _motion_kernel(width, sigma):
    k = np.exp(-np.arange(width) ** 2 / (2 * sigma ** 2)) / (np.sqrt(2 * np.pi) * sigma)
    return k / np.sum(k)


def _shift(image, dx, dy):
    if dx < 0:
        shifted = np.roll(image, shift=image.shape[1] + dx, axis=1)
        shifted[:, dx:] = shifted[:, dx - 1:dx]
    elif dx > 0:
        shifted = np.roll(image, shift=dx, axis=1)
        shifted[:, :dx] = shifted[:, dx:dx + 1]
    else:
        shifted = image
    if dy < 0:
        shifted = np.roll(shifted, shift=image.shape[0] + dy, axis=0)
        shifted[dy:, :] = shifted[dy - 1:dy, :]
    elif dy > 0:
        shifted = np.roll(shifted, shift=dy, axis=0)
        shifted[:dy, :] = shifted[dy:dy + 1, :]
    return shifted


def _motion_blur(x, radius, sigma, angle):
    width = radius * 2 + 1
    kernel = _motion_kernel(width, sigma)
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hypot = math.hypot(point[0], point[1])
    blurred = np.zeros_like(x, dtype=np.float32)
    for i in range(width):
        dy = -math.ceil(((i * point[0]) / hypot) - 0.5)
        dx = -math.ceil(((i * point[1]) / hypot) - 0.5)
        if abs(dy) >= x.shape[0] or abs(dx) >= x.shape[1]:
            break
        blurred = blurred + kernel[i] * _shift(x, dx, dy)
    return blurred


@lru_cache(maxsize=1)
def _frost_images():
    import importlib.util

    spec = importlib.util.find_spec("imagecorruptions")
    if spec is None or spec.origin is None:  # pragma: no cover
        raise ImportError("pip install imagecorruptions (needed only for its frost images)")
    root = Path(spec.origin).parent / "frost"
    names = ["frost1.png", "frost2.png", "frost3.png", "frost4.jpg", "frost5.jpg", "frost6.jpg"]
    images = []
    for name in names:
        img = cv2.imread(str(root / name))
        if img is None:
            raise FileNotFoundError(root / name)
        images.append(cv2.resize(img, (0, 0), fx=0.2, fy=0.2))
    return images


# ------------------------------------------------------------------
# The 15 CIFAR corruptions. Input: uint8 [32,32,3]; output float [0,255].
# ------------------------------------------------------------------

def gaussian_noise(x, severity, rng):
    c = [0.04, 0.06, .08, .09, .10][severity - 1]
    x = np.array(x) / 255.
    return np.clip(x + rng.normal(size=x.shape, scale=c), 0, 1) * 255


def shot_noise(x, severity, rng):
    c = [500, 250, 100, 75, 50][severity - 1]
    x = np.array(x) / 255.
    return np.clip(rng.poisson(x * c) / c, 0, 1) * 255


def impulse_noise(x, severity, rng):
    # Same logic as skimage.util.random_noise(mode='s&p', salt_vs_pepper=0.5).
    c = [.01, .02, .03, .05, .07][severity - 1]
    x = np.array(x) / 255.
    out = x.copy()
    flipped = rng.random(x.shape) < c
    salted = rng.random(x.shape) < 0.5
    out[flipped & salted] = 1.0
    out[flipped & ~salted] = 0.0
    return np.clip(out, 0, 1) * 255


def defocus_blur(x, severity, rng):
    c = [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (1, 0.2), (1.5, 0.1)][severity - 1]
    x = np.array(x) / 255.
    kernel = disk(radius=c[0], alias_blur=c[1])
    channels = [cv2.filter2D(x[:, :, d], -1, kernel) for d in range(3)]
    return np.clip(np.stack(channels, axis=-1), 0, 1) * 255


def glass_blur(x, severity, rng):
    c = [(0.05, 1, 1), (0.25, 1, 1), (0.4, 1, 1), (0.25, 1, 2), (0.4, 1, 2)][severity - 1]
    x = np.uint8(_gaussian(np.array(x) / 255., sigma=c[0], multichannel=True) * 255)
    for _ in range(c[2]):
        for h in range(32 - c[1], c[1], -1):
            for w in range(32 - c[1], c[1], -1):
                dx, dy = rng.integers(-c[1], c[1], size=(2,))
                hp, wp = h + dy, w + dx
                # The reference "swap" uses NumPy views, so it really copies
                # x[hp, wp] into x[h, w]. We keep that exact behaviour to
                # match the published CIFAR-10-C distribution.
                x[h, w] = x[hp, wp]
    return np.clip(_gaussian(x / 255., sigma=c[0], multichannel=True), 0, 1) * 255


def motion_blur(x, severity, rng):
    c = [(10, 1), (10, 1.5), (10, 2), (10, 2.5), (12, 3)][severity - 1]
    x = np.array(x).astype(np.float32)
    x = _motion_blur(x, radius=c[0], sigma=c[1], angle=rng.uniform(-45, 45))
    return np.clip(x, 0, 255)


def zoom_blur(x, severity, rng):
    c = [np.arange(1, 1.06, 0.01), np.arange(1, 1.11, 0.01), np.arange(1, 1.16, 0.01),
         np.arange(1, 1.21, 0.01), np.arange(1, 1.26, 0.01)][severity - 1]
    x = (np.array(x) / 255.).astype(np.float32)
    out = np.zeros_like(x)
    for zoom_factor in c:
        out += clipped_zoom(x, zoom_factor)
    x = (x + out) / (len(c) + 1)
    return np.clip(x, 0, 1) * 255


def snow(x, severity, rng):
    c = [(0.1, 0.2, 1, 0.6, 8, 3, 0.95),
         (0.1, 0.2, 1, 0.5, 10, 4, 0.9),
         (0.15, 0.3, 1.75, 0.55, 10, 4, 0.9),
         (0.25, 0.3, 2.25, 0.6, 12, 6, 0.85),
         (0.3, 0.3, 1.25, 0.65, 14, 12, 0.8)][severity - 1]
    x = np.array(x, dtype=np.float32) / 255.
    layer = rng.normal(size=x.shape[:2], loc=c[0], scale=c[1])
    layer = clipped_zoom(layer[..., np.newaxis], c[2])
    layer[layer < c[3]] = 0
    layer = (np.clip(layer.squeeze(), 0, 1) * 255).astype(np.uint8)
    layer = _motion_blur(layer.astype(np.float32), radius=c[4], sigma=c[5],
                         angle=rng.uniform(-135, -45))
    layer = np.round(np.clip(layer, 0, 255)) / 255.  # emulate 8-bit PNG round trip
    layer = layer[..., np.newaxis].astype(np.float32)
    gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).reshape(32, 32, 1)
    x = c[6] * x + (1 - c[6]) * np.maximum(x, gray * 1.5 + 0.5)
    return np.clip(x + layer + np.rot90(layer, k=2), 0, 1) * 255


def frost(x, severity, rng):
    c = [(1, 0.2), (1, 0.3), (0.9, 0.4), (0.85, 0.4), (0.75, 0.45)][severity - 1]
    idx = rng.integers(5)
    fr = _frost_images()[idx]
    xs = rng.integers(0, fr.shape[0] - 32)
    ys = rng.integers(0, fr.shape[1] - 32)
    fr = fr[xs:xs + 32, ys:ys + 32][..., [2, 1, 0]]
    return np.clip(c[0] * np.array(x) + c[1] * fr, 0, 255)


def fog(x, severity, rng):
    c = [(.2, 3), (.5, 3), (.75, 2.5), (1, 2), (1.5, 1.75)][severity - 1]
    x = np.array(x) / 255.
    max_val = x.max()
    x = x + c[0] * plasma_fractal(rng, wibbledecay=c[1])[:32, :32][..., np.newaxis]
    return np.clip(x * max_val / (max_val + c[0]), 0, 1) * 255


def brightness(x, severity, rng):
    c = [.05, .1, .15, .2, .3][severity - 1]
    x = np.array(x) / 255.
    x = rgb_to_hsv(x)
    x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
    x = hsv_to_rgb(x)
    return np.clip(x, 0, 1) * 255


def contrast(x, severity, rng):
    c = [.75, .5, .4, .3, 0.15][severity - 1]
    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def elastic_transform(image, severity, rng):
    S = 32
    c = [(S * 0, S * 0, S * 0.08), (S * 0.05, S * 0.2, S * 0.07), (S * 0.08, S * 0.06, S * 0.06),
         (S * 0.1, S * 0.04, S * 0.05), (S * 0.1, S * 0.03, S * 0.03)][severity - 1]
    image = np.array(image, dtype=np.float32) / 255.
    shape = image.shape
    shape_size = shape[:2]
    center_square = np.float32(shape_size) // 2
    square_size = min(shape_size) // 3
    pts1 = np.float32([center_square + square_size,
                       [center_square[0] + square_size, center_square[1] - square_size],
                       center_square - square_size])
    pts2 = pts1 + rng.uniform(-c[2], c[2], size=pts1.shape).astype(np.float32)
    M = cv2.getAffineTransform(pts1, pts2)
    image = cv2.warpAffine(image, M, shape_size[::-1], borderMode=cv2.BORDER_REFLECT_101)
    dx = (_gaussian(rng.uniform(-1, 1, size=shape[:2]), c[1], False, mode="reflect", truncate=3) * c[0]).astype(np.float32)
    dy = (_gaussian(rng.uniform(-1, 1, size=shape[:2]), c[1], False, mode="reflect", truncate=3) * c[0]).astype(np.float32)
    dx, dy = dx[..., np.newaxis], dy[..., np.newaxis]
    x, y, z = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]), np.arange(shape[2]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1)), np.reshape(z, (-1, 1))
    return np.clip(map_coordinates(image, indices, order=1, mode="reflect").reshape(shape), 0, 1) * 255


def pixelate(x, severity, rng):
    c = [0.95, 0.9, 0.85, 0.75, 0.65][severity - 1]
    img = Image.fromarray(np.asarray(x, dtype=np.uint8))
    img = img.resize((int(32 * c), int(32 * c)), Image.BOX)
    img = img.resize((32, 32), Image.BOX)
    return np.asarray(img, dtype=np.float64)


def jpeg_compression(x, severity, rng):
    c = [80, 65, 58, 50, 40][severity - 1]
    buffer = BytesIO()
    Image.fromarray(np.asarray(x, dtype=np.uint8)).save(buffer, "JPEG", quality=c)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float64)


CORRUPTION_FUNCTIONS = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur,
    "glass_blur": glass_blur,
    "motion_blur": motion_blur,
    "zoom_blur": zoom_blur,
    "snow": snow,
    "frost": frost,
    "fog": fog,
    "brightness": brightness,
    "contrast": contrast,
    "elastic_transform": elastic_transform,
    "pixelate": pixelate,
    "jpeg_compression": jpeg_compression,
}
assert set(CORRUPTION_FUNCTIONS) == set(CORRUPTION_TYPES)


def corrupt_image(image_rgb: np.ndarray, corruption_type: str, severity: int,
                  seed: int) -> np.ndarray:
    """Apply one corruption deterministically; returns uint8 [32,32,3]."""

    if image_rgb.shape != (32, 32, 3) or image_rgb.dtype != np.uint8:
        raise ContractError("Expected uint8 image of shape (32, 32, 3).")
    if corruption_type == "clean":
        if severity != 0:
            raise ContractError("Clean images must have severity 0.")
        return image_rgb.copy()
    if corruption_type not in CORRUPTION_FUNCTIONS:
        raise ContractError(f"Unknown corruption: {corruption_type}")
    if severity not in SEVERITIES:
        raise ContractError("Severity must be 1-5.")
    rng = np.random.default_rng(seed)
    out = CORRUPTION_FUNCTIONS[corruption_type](image_rgb.copy(), severity, rng)
    out = np.asarray(out, dtype=np.float64)
    if out.shape != (32, 32, 3) or not np.isfinite(out).all():
        raise ContractError(f"{corruption_type} produced an invalid image.")
    # Reference code stores np.uint8(float_output) (truncation) after clipping.
    return np.uint8(np.clip(out, 0, 255))


# ------------------------------------------------------------------
# Fit/dev assignment: one copy per type per image, cycling severities
# ------------------------------------------------------------------

SPLIT_CODES = {"calibrator_fit": 1, "calibrator_dev": 2}


def build_assignment(manifest_records, splits=("calibrator_fit", "calibrator_dev"),
                     base_seed: int = CORRUPTION_BASE_SEED) -> list[dict]:
    """Rows: clean + one copy per corruption type for every fit/dev image.

    Within each (split, class, type), source IDs are permuted with a
    registered seed and severities cycle 1..5 along the permutation.
    """

    rows = []
    for split in splits:
        if split not in SPLIT_CODES:
            raise ContractError(f"Corruptions are only generated for {tuple(SPLIT_CODES)}.")
        records = sorted((r for r in manifest_records if r["split"] == split),
                         key=lambda r: r["source_id"])
        for r in records:
            rows.append({**r, "corruption_type": "clean", "family": "clean", "severity": 0})
        for t_idx, ctype in enumerate(CORRUPTION_TYPES):
            for label in range(10):
                ids = [r for r in records if r["label"] == label]
                rng = np.random.default_rng([base_seed, SPLIT_CODES[split], t_idx, label])
                perm = rng.permutation(len(ids))
                for rank, i in enumerate(perm):
                    rows.append({**ids[i], "corruption_type": ctype,
                                 "family": CORRUPTION_TO_FAMILY[ctype],
                                 "severity": int(rank % 5 + 1)})
    return rows


# ------------------------------------------------------------------
# Official CIFAR-10-C loader (final evaluation only)
# ------------------------------------------------------------------

CIFAR10C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"
CIFAR10C_MD5 = "56bf5dcef84df0e2308c6dcbcbbd8499"


def load_cifar10c_block(root, corruption_type: str, severity: int,
                        test_labels: np.ndarray) -> np.ndarray:
    """Return the 10,000 official images for one (type, severity).

    Rows (severity-1)*10000 ... severity*10000-1 of ``<type>.npy`` are in
    the same order as the official CIFAR-10 test set. Labels are checked
    against ``test_labels`` for this block.
    """

    root = Path(root)
    if corruption_type not in CORRUPTION_FUNCTIONS or severity not in SEVERITIES:
        raise ContractError("Invalid CIFAR-10-C condition.")
    images = np.load(root / f"{corruption_type}.npy", mmap_mode="r")
    labels = np.load(root / "labels.npy", mmap_mode="r")
    if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
        raise ContractError(f"Unexpected CIFAR-10-C array for {corruption_type}: {images.shape}")
    if labels.shape != (50000,):
        raise ContractError("Unexpected CIFAR-10-C labels shape.")
    lo, hi = (severity - 1) * 10000, severity * 10000
    if not np.array_equal(np.asarray(labels[lo:hi]).astype(np.int64), np.asarray(test_labels, dtype=np.int64)):
        raise ContractError(f"CIFAR-10-C labels do not match the test set ({corruption_type}, s{severity}).")
    return np.ascontiguousarray(images[lo:hi])
