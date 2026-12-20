"""Extract frozen-backbone logits for corrupted images (S1/S2 integration).

--set calib : all 80,000 calibrator_fit/dev rows (clean + generated corruptions)
              -> artifacts/logits/calib_seed_<seed>.npz
--set test  : official clean test + CIFAR-10-C (760,000 rows per seed)
              -> artifacts/logits/test_seed_<seed>.npz   (REQUIRES protocol lock)

Uses Student 1's checkpoint finder/loader, frozen eval-mode models and the
train-only normalisation from manifests/normalization.json.

Example
  python -m scripts.extract_condition_logits --set calib --checkpoint-root /path/to/checkpoints
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts.extract_logits import find_checkpoint
from src.cache_io import META_FIELDS, load_cache, save_cache, sha256_file
from src.checkpoint import load_frozen_model
from src.data import build_transform, load_normalization
from src.model import build_model, forward_logits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"
SEEDS = (42, 123, 2026)


class Normalizer:
    def __init__(self, device):
        mean, std = load_normalization()
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.device = device

    def __call__(self, images_uint8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div(255.0)
        return ((x - self.mean) / self.std).contiguous()


def check_normalizer_matches_s1(norm: Normalizer, image: np.ndarray):
    """Our batched preprocessing must equal S1's eval transform."""

    reference = build_transform("calibrator_dev")(image)
    ours = norm(image[None])[0].cpu()
    if not torch.allclose(reference, ours, atol=1e-6):
        raise RuntimeError("Batched normalisation differs from S1's eval transform.")


@torch.inference_mode()
def run_models(models, norm, images, batch_size):
    outs = {seed: [] for seed in models}
    for i in range(0, len(images), batch_size):
        x = norm(images[i:i + batch_size])
        for seed, model in models.items():
            outs[seed].append(forward_logits(model, x).float().cpu().numpy())
    return {seed: np.concatenate(v).astype(np.float32) for seed, v in outs.items()}


def load_models(checkpoint_root, seeds, device):
    models, hashes = {}, {}
    for seed in seeds:
        path, digest = find_checkpoint(Path(checkpoint_root), seed)
        model = load_frozen_model(build_model(), path, device)
        model.eval()
        model.requires_grad_(False)
        models[seed], hashes[seed] = model, digest
        print(f"Loaded seed {seed}: {path} ({digest[:12]}...)", flush=True)
    return models, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=["calib", "test"])
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--images", type=Path, default=ARTIFACTS / "corruptions" / "calib_images.npz")
    parser.add_argument("--cifar10c-root", type=Path, default=ARTIFACTS / "CIFAR-10-C")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS / "logits")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    norm = Normalizer(device)
    models, hashes = load_models(args.checkpoint_root, args.seeds, device)
    start = time.time()

    if args.set == "calib":
        cache = load_cache(args.images, "images")
        clean_idx = np.flatnonzero(cache["corruption_types"] == "clean")[0]
        check_normalizer_matches_s1(norm, cache["images"][clean_idx])
        logits = run_models(models, norm, cache["images"], args.batch_size)
        meta = {k: cache[k] for k in META_FIELDS}
        for seed in args.seeds:
            out = args.output_dir / f"calib_seed_{seed}.npz"
            save_cache(out, meta, "logits", logits[seed], extra={
                "model_seed": seed, "checkpoint_sha256": hashes[seed],
                "images_sha256": sha256_file(args.images), "device": str(device),
                "torch_version": torch.__version__})
            acc = np.mean(logits[seed].argmax(1) == meta["labels"])
            print(f"Saved {out} ({len(meta['labels'])} rows, mean accuracy {acc:.4f})")
    else:
        from src.test_access import iter_test_conditions

        metas, per_seed = [], {s: [] for s in args.seeds}
        for meta, images in iter_test_conditions(args.cifar10c_root, data_root=args.data_root):
            out = run_models(models, norm, images, args.batch_size)
            metas.append(meta)
            for seed in args.seeds:
                per_seed[seed].append(out[seed])
            print(f"  {meta['corruption_types'][0]} s{meta['severities'][0]} "
                  f"({time.time() - start:.0f}s)", flush=True)
        meta = {k: np.concatenate([m[k] for m in metas]) for k in META_FIELDS}
        for seed in args.seeds:
            out = args.output_dir / f"test_seed_{seed}.npz"
            save_cache(out, meta, "logits", np.concatenate(per_seed[seed]), extra={
                "model_seed": seed, "checkpoint_sha256": hashes[seed], "device": str(device)})
            print(f"Saved {out}")
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
