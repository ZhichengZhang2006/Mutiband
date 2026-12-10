"""Cached paired dataset loader with optional D4 geometric augmentations."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifests(manifests_dir: Path, split_sha_json: Path, datasets):
    expected = json.loads(split_sha_json.read_text(encoding="utf-8"))
    actual = {}
    for ds in datasets:
        actual[ds] = {}
        for split in ("train", "val", "test"):
            p = manifests_dir / ds / f"{split}.csv"
            digest = sha256_file(p)
            if digest != expected[ds][split]:
                raise ValueError(f"Manifest SHA-256 mismatch for {ds}/{split}: {digest} != {expected[ds][split]}")
            actual[ds][split] = digest
    return actual


class CachedPairs:
    def __init__(self, dataset: str, split: str, cache_root: Path = Path("cache")):
        folder = cache_root / dataset
        self.inputs = np.load(folder / f"{split}_input.npy", mmap_mode="r")
        self.targets = np.load(folder / f"{split}_target.npy", mmap_mode="r")

    def __len__(self) -> int:
        return len(self.inputs)

    def batch(self, indices, device: torch.device, rng: np.random.Generator = None, aug: bool = False, crop_prob: float = 0.0, crop_min_scale: float = 0.75):
        inp = np.array(self.inputs[indices], copy=True)
        tgt = np.array(self.targets[indices], copy=True)

        if aug and rng is not None:
            for i in range(len(indices)):
                if rng.random() < 0.5:
                    inp[i] = inp[i, :, ::-1, :]
                    tgt[i] = tgt[i, :, ::-1, :]
                if rng.random() < 0.5:
                    inp[i] = inp[i, ::-1, :, :]
                    tgt[i] = tgt[i, ::-1, :, :]
                k = int(rng.integers(0, 4))
                if k:
                    inp[i] = np.rot90(inp[i], k, axes=(0, 1))
                    tgt[i] = np.rot90(tgt[i], k, axes=(0, 1))
        elif rng is not None:
            flips = rng.random(len(indices)) < 0.5
            if np.any(flips):
                inp[flips] = inp[flips, :, ::-1, :]
                tgt[flips] = tgt[flips, :, ::-1, :]

        inp_t = torch.from_numpy(np.ascontiguousarray(inp)).permute(0, 3, 1, 2).to(device).float().div_(255.0)
        tgt_t = torch.from_numpy(np.ascontiguousarray(tgt)).permute(0, 3, 1, 2).to(device).float().div_(255.0)

        if aug and rng is not None and crop_prob > 0.0:
            _, _, h, w = inp_t.shape
            for i in range(len(indices)):
                if rng.random() < crop_prob:
                    scale = float(rng.uniform(crop_min_scale, 1.0))
                    cs = max(64, int(round(min(h, w) * scale)))
                    if cs < h and cs < w:
                        y0 = int(rng.integers(0, h - cs + 1))
                        x0 = int(rng.integers(0, w - cs + 1))
                        inp_t[i : i + 1] = F.interpolate(inp_t[i : i + 1, :, y0 : y0 + cs, x0 : x0 + cs], size=(h, w), mode="bilinear", align_corners=False)
                        tgt_t[i : i + 1] = F.interpolate(tgt_t[i : i + 1, :, y0 : y0 + cs, x0 : x0 + cs], size=(h, w), mode="bilinear", align_corners=False)

        return inp_t, tgt_t
