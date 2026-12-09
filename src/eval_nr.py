"""Evaluate a trained DM-OBNet checkpoint on unpaired NR datasets (U45, CH60/C60, EUVP)."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.metrics import nr_metrics
from src.models import DMOBNet

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_niqe(device: torch.device):
    try:
        import pyiqa

        return pyiqa.create_metric("niqe", device=device).eval()
    except Exception:
        return None


@torch.inference_mode()
def evaluate_nr(
    checkpoint_path: Path,
    dataset_root: Path,
    datasets: tuple,
    out_dir: Path,
    device: torch.device = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = DMOBNet(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    niqe_fn = load_niqe(device)

    all_summaries = {}
    for ds in datasets:
        folder = dataset_root / ds / "test"
        if not folder.is_dir():
            folder = dataset_root / ds
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")

        records = []
        for p in paths:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.array(rgb, dtype=np.uint8, copy=True)
            raw = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            pred = model(raw).float().clamp(0.0, 1.0)
            img_np = pred[0].permute(1, 2, 0).cpu().numpy()
            nm = nr_metrics(img_np)
            row = {
                "id": p.relative_to(folder).as_posix(),
                "uciqe": nm["uciqe"],
                "uiqm": nm["uiqm"],
                "entropy": nm["entropy"],
            }
            if niqe_fn is not None:
                try:
                    row["niqe"] = float(niqe_fn(pred).item())
                except Exception:
                    pass
            records.append(row)

        ds_dir = out_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        with (ds_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        keys = [k for k in records[0] if k != "id"]
        mean_scores = {k: float(np.mean([r[k] for r in records])) for k in keys}
        summary = {"dataset": ds, "count": len(records), "checkpoint": str(checkpoint_path), "mean": mean_scores}
        (ds_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        all_summaries[ds] = summary
        print(f"[NR {ds}] ({len(records)} imgs) | " + " | ".join(f"{k}={mean_scores[k]:.4f}" for k in keys), flush=True)

    (out_dir / "nr_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    return all_summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, default=Path("/home/user/UnderWaterDataset"))
    p.add_argument("--datasets", nargs="+", default=["U45", "CH60", "EUVP"])
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    evaluate_nr(args.checkpoint, args.dataset_root, tuple(args.datasets), args.out_dir)


if __name__ == "__main__":
    main()
