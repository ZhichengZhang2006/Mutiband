"""Build 256x256 .npy dataset caches cleanly from locked manifests for Colab / new hosts."""

import argparse
from pathlib import Path
import csv
import os

import numpy as np
from PIL import Image, ImageOps

from src.data_cache import verify_manifests


def _try_with_ext_fallback(path: Path):
    if path.is_file():
        return path
    parent = path.parent
    if not parent.is_dir():
        return None
    stem = path.stem
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"):
        alt = parent / f"{stem}{ext}"
        if alt.is_file():
            return alt
    return None


def _resolve_media_path(raw_path: str, dataset_root: Path, dataset_name: str, split: str, kind: str) -> Path:
    norm = raw_path.replace("\\", "/")
    marker = "UnderWaterDataset/"
    rel = norm.split(marker, 1)[1] if marker in norm else norm
    found = _try_with_ext_fallback(dataset_root / rel)
    if found is not None:
        return found

    # Fallback if Drive extracted with an extra UnderWaterDataset nesting or split naming variation
    found = _try_with_ext_fallback(dataset_root / "UnderWaterDataset" / rel)
    if found is not None:
        return found

    fname = Path(rel).name
    ds_dir = dataset_root / dataset_name
    if not ds_dir.is_dir() and (dataset_root / "UnderWaterDataset" / dataset_name).is_dir():
        ds_dir = dataset_root / "UnderWaterDataset" / dataset_name

    # Common direct split and non-split layouts (with automatic extension fallback)
    split_candidates = [
        ds_dir / split / ("GT" if kind == "target" else "input") / fname,
        ds_dir / split / ("target" if kind == "target" else "input") / fname,
        ds_dir / ("test" if split == "test" else "train") / ("GT" if kind == "target" else "input") / fname,
        ds_dir / ("train" if split in ("train", "val") else "test") / ("GT" if kind == "target" else "input") / fname,
        ds_dir / ("GT" if kind == "target" else "input") / fname,
        ds_dir / ("target" if kind == "target" else "input") / fname,
        ds_dir / ("reference-890" if kind == "target" else "raw-890") / fname,
    ]
    for p in split_candidates:
        found = _try_with_ext_fallback(p)
        if found is not None:
            return found

    raise FileNotFoundError(f"Could not locate {dataset_name}/{split} {kind} image for manifest entry: {raw_path} under {dataset_root}")


def _load_rgb_u8(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def build_dataset_cache(
    dataset: str,
    dataset_root: Path,
    manifests_dir: Path,
    cache_root: Path,
    size: int = 256,
):
    out_dir = cache_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        csv_path = manifests_dir / dataset / f"{split}.csv"
        with csv_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        n = len(rows)
        in_npy = out_dir / f"{split}_input.npy"
        tgt_npy = out_dir / f"{split}_target.npy"
        if in_npy.is_file() and tgt_npy.is_file():
            try:
                in_mm = np.load(in_npy, mmap_mode="r")
                tgt_mm = np.load(tgt_npy, mmap_mode="r")
                if in_mm.shape == (n, size, size, 3) and tgt_mm.shape == (n, size, size, 3):
                    print(f"[SKIP] {dataset}/{split}: cached ({n} pairs)", flush=True)
                    continue
            except Exception:
                pass

        print(f"[BUILD] {dataset}/{split}: {n} pairs...", flush=True)
        in_arr = np.empty((n, size, size, 3), dtype=np.uint8)
        tgt_arr = np.empty((n, size, size, 3), dtype=np.uint8)
        for i, row in enumerate(rows):
            in_p = _resolve_media_path(row["input"], dataset_root, dataset, split, "input")
            tgt_p = _resolve_media_path(row["target"], dataset_root, dataset, split, "target")
            in_arr[i] = _load_rgb_u8(in_p, size)
            tgt_arr[i] = _load_rgb_u8(tgt_p, size)
        tmp_in = out_dir / f".{split}_input.tmp.npy"
        tmp_tgt = out_dir / f".{split}_target.tmp.npy"
        np.save(tmp_in, in_arr)
        np.save(tmp_tgt, tgt_arr)
        os.replace(tmp_in, in_npy)
        os.replace(tmp_tgt, tgt_npy)
        print(f"[DONE]  {dataset}/{split}: saved {in_arr.shape}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True, help="Path to UnderWaterDataset directory")
    p.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p.add_argument("--cache-root", type=Path, default=Path("cache"))
    p.add_argument("--split-sha", type=Path, default=Path("baseline_a0/split_sha256.json"))
    p.add_argument("--datasets", nargs="+", default=["UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"])
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()

    verify_manifests(args.manifests_dir, args.split_sha, args.datasets)
    print(f"[VERIFIED] Manifest SHA-256 matched for {args.datasets}", flush=True)
    for ds in args.datasets:
        build_dataset_cache(ds, args.dataset_root, args.manifests_dir, args.cache_root, size=args.size)


if __name__ == "__main__":
    main()
