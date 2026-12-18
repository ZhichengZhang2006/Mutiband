"""Cached paired dataset loader with fast GPU-native D4 geometric augmentations."""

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
    def __init__(self, dataset: str, split: str, cache_root: Path = Path("cache"), preload: bool = True):
        folder = cache_root / dataset
        inp_np = np.load(folder / f"{split}_input.npy", mmap_mode="r")
        tgt_np = np.load(folder / f"{split}_target.npy", mmap_mode="r")
        if preload and inp_np.nbytes <= 1_500_000_000:
            # Keep uint8 CHW tensors in RAM for near-zero CPU overhead under shared-host contention
            self.inputs_t = torch.from_numpy(np.ascontiguousarray(inp_np)).permute(0, 3, 1, 2).contiguous()
            self.targets_t = torch.from_numpy(np.ascontiguousarray(tgt_np)).permute(0, 3, 1, 2).contiguous()
            self.inputs = None
            self.targets = None
            self._len = int(self.inputs_t.shape[0])
        else:
            self.inputs_t = None
            self.targets_t = None
            self.inputs = inp_np
            self.targets = tgt_np
            self._len = int(len(inp_np))

    def __len__(self) -> int:
        return self._len

    def batch(
        self,
        indices,
        device: torch.device,
        rng: np.random.Generator = None,
        aug: bool = False,
        crop_prob: float = 0.0,
        crop_min_scale: float = 0.75,
    ):
        if self.inputs_t is not None:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            inp_t = self.inputs_t.index_select(0, idx_t).to(device, non_blocking=True).float().div_(255.0)
            tgt_t = self.targets_t.index_select(0, idx_t).to(device, non_blocking=True).float().div_(255.0)
        else:
            inp = np.ascontiguousarray(self.inputs[indices])
            tgt = np.ascontiguousarray(self.targets[indices])
            inp_t = torch.from_numpy(inp).permute(0, 3, 1, 2).to(device, non_blocking=True).float().div_(255.0)
            tgt_t = torch.from_numpy(tgt).permute(0, 3, 1, 2).to(device, non_blocking=True).float().div_(255.0)

        if aug and rng is not None:
            b, _, h, w = inp_t.shape
            hflips = rng.random(b) < 0.5
            vflips = rng.random(b) < 0.5
            rots = rng.integers(0, 4, size=b)
            # Vectorized fast GPU flips/rotations
            for i in range(b):
                if hflips[i]:
                    inp_t[i] = torch.flip(inp_t[i], dims=(-1,))
                    tgt_t[i] = torch.flip(tgt_t[i], dims=(-1,))
                if vflips[i]:
                    inp_t[i] = torch.flip(inp_t[i], dims=(-2,))
                    tgt_t[i] = torch.flip(tgt_t[i], dims=(-2,))
                k = int(rots[i])
                if k:
                    inp_t[i] = torch.rot90(inp_t[i], k, dims=(-2, -1))
                    tgt_t[i] = torch.rot90(tgt_t[i], k, dims=(-2, -1))

            if crop_prob > 0.0:
                for i in range(b):
                    if rng.random() < crop_prob:
                        scale = float(rng.uniform(crop_min_scale, 1.0))
                        cs = max(64, int(round(min(h, w) * scale)))
                        if cs < h and cs < w:
                            y0 = int(rng.integers(0, h - cs + 1))
                            x0 = int(rng.integers(0, w - cs + 1))
                            inp_t[i : i + 1] = F.interpolate(
                                inp_t[i : i + 1, :, y0 : y0 + cs, x0 : x0 + cs],
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            )
                            tgt_t[i : i + 1] = F.interpolate(
                                tgt_t[i : i + 1, :, y0 : y0 + cs, x0 : x0 + cs],
                                size=(h, w),
                                mode="bilinear",
                                align_corners=False,
                            )
        elif rng is not None:
            flips = rng.random(len(indices)) < 0.5
            for i, f in enumerate(flips):
                if f:
                    inp_t[i] = torch.flip(inp_t[i], dims=(-1,))
                    tgt_t[i] = torch.flip(tgt_t[i], dims=(-1,))

        return inp_t, tgt_t
