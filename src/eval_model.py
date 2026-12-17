"""Evaluate a trained DM-OBNet checkpoint on the locked test split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.data_cache import CachedPairs, sha256_file, verify_manifests
from src.metrics import load_lpips, mambacue_metrics, nr_metrics, paired_metrics, profile_model
from src.models import build_model

METRICS = ("psnr", "ssim", "mse", "uciqe", "uiqm", "lpips_vgg", "deltae00", "entropy", "ssim5", "uciqe_m", "uiqm_m")


def write_csv_atomic(path: Path, records: list):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


@torch.inference_mode()
def evaluate_checkpoint(
    dataset: str,
    checkpoint_path: Path,
    out_dir: Path,
    cache_root: Path = Path("cache"),
    manifests_dir: Path = Path("manifests"),
    split_sha_json: Path = Path("baseline_a0/split_sha256.json"),
    device: torch.device = None,
    smoke: bool = False,
    split: str = "test",
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    hashes = verify_manifests(manifests_dir, split_sha_json, [dataset])
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_kwargs = ckpt["model_kwargs"]
    model = build_model(model_kwargs).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    eff = profile_model(model, device, size=256)
    lpips_fn = load_lpips(device)

    manifest = manifests_dir / dataset / f"{split}.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    data = CachedPairs(dataset, split, cache_root=cache_root)
    if len(data) != len(ids):
        raise ValueError(f"{split} cache count {len(data)} != manifest count {len(ids)}")
    if smoke:
        ids = ids[:4]

    records = []
    for i, img_id in enumerate(ids):
        raw, target = data.batch([i], device)
        pred = model(raw).float().clamp(0.0, 1.0)
        if not bool(torch.isfinite(pred).all()):
            raise FloatingPointError(f"Non-finite output for {dataset}/{img_id}")
        img_np = pred[0].permute(1, 2, 0).cpu().numpy()
        ref_np = target[0].permute(1, 2, 0).cpu().numpy()
        pm = paired_metrics(img_np, ref_np)
        nm = nr_metrics(img_np)
        mm = mambacue_metrics(img_np, ref_np)
        lp = float(lpips_fn(pred, target).item())
        row = {
            "id": img_id,
            "psnr": pm["psnr"],
            "ssim": pm["ssim"],
            "mse": pm["mse"],
            "uciqe": nm["uciqe"],
            "uiqm": nm["uiqm"],
            "lpips_vgg": lp,
            "deltae00": pm["deltae00"],
            "entropy": nm["entropy"],
            "ssim5": mm["ssim5"],
            "uciqe_m": mm["uciqe_m"],
            "uiqm_m": mm["uiqm_m"],
        }
        records.append(row)

    write_csv_atomic(out_dir / "per_image.csv", records)
    mean_scores = {k: float(np.mean([r[k] for r in records])) for k in METRICS}
    summary = {
        "dataset": dataset,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "split": split,
        "test_manifest_sha256": hashes[dataset][split],
        "test_count": len(records),
        "best_epoch": ckpt.get("epoch"),
        "val_psnr": ckpt.get("val_psnr"),
        "selected_source": ckpt.get("source"),
        "model_kwargs": model_kwargs,
        "efficiency": eff,
        "mean": mean_scores,
        "per_image_sha256": sha256_file(out_dir / "per_image.csv"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{dataset}] {split.upper()} ({len(records)} imgs) | " + " | ".join(f"{k}={mean_scores[k]:.5f}" for k in ("psnr", "ssim", "mse", "uciqe", "uiqm", "lpips_vgg")), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("cache"))
    p.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p.add_argument("--split-sha", type=Path, default=Path("baseline_a0/split_sha256.json"))
    p.add_argument("--split", default="test", choices=("val", "test"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    evaluate_checkpoint(
        dataset=args.dataset,
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        cache_root=args.cache_root,
        manifests_dir=args.manifests_dir,
        split_sha_json=args.split_sha,
        smoke=args.smoke,
        split=args.split,
    )


if __name__ == "__main__":
    main()
