"""Evaluate a trained DM-OBNet checkpoint on unpaired NR datasets (U45, CH60/C60, EUVP).

Uses the exact benchmark protocol (UCIQE, NIQE, URanker, Entropy, UIQM) from
/home/user/MambaCue/utils when available, with graceful fallback to src.metrics.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.metrics import nr_metrics
from src.models import build_model

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_benchmark_nr_backend(mambacue_dir: Path):
    """Load exact NIQE + URanker + Evaluator backend from MambaCue if present."""
    if not mambacue_dir.is_dir():
        return None
    orig_cwd = os.getcwd()
    try:
        sys.path.insert(0, str(mambacue_dir))
        os.chdir(str(mambacue_dir))
        from utils.metrics import getEntropy, getNIQE, getUCIQE, getUIQM, getURanker
        from utils.uranker.uranker_model import URanker
        from utils.uranker.uranker_utils import get_option

        options = get_option("utils/uranker/URanker.yaml")
        opt = options["model"]
        all_args = list(opt.keys())
        model_args = {all_args[i + 4]: opt.get(all_args[i + 4]) for i in range(len(all_args) - 4)}
        uranker_model = URanker(**model_args)
        ckpt_dict = torch.load("utils/uranker/URanker_ckpt.pth", map_location="cpu")["net"]
        cleaned = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt_dict.items()}
        uranker_model.load_state_dict(cleaned, strict=True)
        uranker_model = uranker_model.cpu().eval()

        def compute_one(img_hwc_float01: np.ndarray) -> dict:
            cur = os.getcwd()
            os.chdir(str(mambacue_dir))
            try:
                batch = img_hwc_float01[None].astype(np.float32)
                return {
                    "uciqe": float(getUCIQE(batch)),
                    "niqe": float(getNIQE(batch)),
                    "uranker": float(getURanker(batch, uranker_model)),
                    "entropy": float(getEntropy(batch)),
                    "uiqm": float(getUIQM(batch)),
                }
            finally:
                os.chdir(cur)

        return compute_one
    except Exception as exc:
        print(f"[WARN] Could not load MambaCue NR backend ({exc}); falling back to src.metrics.", flush=True)
        return None
    finally:
        os.chdir(orig_cwd)


@torch.inference_mode()
def evaluate_nr(
    checkpoint_path: Path,
    dataset_root: Path,
    datasets: tuple,
    out_dir: Path,
    mambacue_dir: Path = Path("/home/user/MambaCue"),
    device: torch.device = None,
    save_preds: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    bench_fn = load_benchmark_nr_backend(mambacue_dir)

    all_summaries = {}
    for ds in datasets:
        folder = dataset_root / ds / "test"
        if not folder.is_dir():
            folder = dataset_root / ds
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")

        pred_dir = out_dir / ds / "pred"
        if save_preds:
            pred_dir.mkdir(parents=True, exist_ok=True)

        records = []
        for p in paths:
            with Image.open(p) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.array(rgb, dtype=np.uint8, copy=True)
            raw = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device).float().div_(255.0)
            pred = model(raw).float().clamp(0.0, 1.0)
            img_np = pred[0].permute(1, 2, 0).cpu().numpy()

            if save_preds:
                out_img = Image.fromarray(np.rint(img_np * 255.0).clip(0, 255).astype(np.uint8))
                out_img.save(pred_dir / (p.stem + ".png"))

            if bench_fn is not None:
                scores = bench_fn(img_np)
            else:
                nm = nr_metrics(img_np)
                scores = {
                    "uciqe": nm["uciqe"],
                    "uiqm": nm["uiqm"],
                    "entropy": nm["entropy"],
                }

            row = {"id": p.relative_to(folder).as_posix(), **scores}
            records.append(row)

        ds_dir = out_dir / ds
        ds_dir.mkdir(parents=True, exist_ok=True)
        with (ds_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        keys = [k for k in records[0] if k != "id"]
        mean_scores = {k: float(np.mean([r[k] for r in records])) for k in keys}
        summary = {
            "dataset": ds,
            "count": len(records),
            "checkpoint": str(checkpoint_path),
            "backend": "mambacue_exact" if bench_fn is not None else "src_metrics_fallback",
            "mean": mean_scores,
        }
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
    p.add_argument("--mambacue-dir", type=Path, default=Path("/home/user/MambaCue"))
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save-preds", action="store_true")
    args = p.parse_args()
    dev = torch.device(args.device) if args.device else None
    evaluate_nr(
        args.checkpoint,
        args.dataset_root,
        tuple(args.datasets),
        args.out_dir,
        mambacue_dir=args.mambacue_dir,
        device=dev,
        save_preds=args.save_preds,
    )


if __name__ == "__main__":
    main()
