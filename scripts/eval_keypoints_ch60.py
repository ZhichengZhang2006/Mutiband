"""Evaluate SIFT keypoint counts (Sheet6 protocol) on CH60 (60 images) for Original and DM-OBNet."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from src.models import build_model

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, default=Path("/home/user/UnderWaterDataset/CH60/test"))
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    sift = cv2.SIFT_create()
    paths = sorted(p for p in args.dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    raw_kps_256, pred_kps_256 = [], []
    raw_kps_native, pred_kps_native = [], []

    for path in paths:
        with Image.open(path) as im:
            rgb_native = ImageOps.exif_transpose(im).convert("RGB")
            rgb_256 = rgb_native.resize((256, 256), Image.Resampling.BILINEAR)

        # 256x256 protocol (matches MambaCue test_nr.py 256x256 predictions)
        arr256 = np.array(rgb_256, dtype=np.uint8, copy=True)
        raw_kps_256.append(len(sift.detect(cv2.cvtColor(arr256, cv2.COLOR_RGB2GRAY), None)))

        x = torch.from_numpy(arr256).permute(2, 0, 1)[None].to(device).float().div_(255.0)
        pred = model(x).float().clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
        pred_u8 = np.rint(pred * 255.0).clip(0, 255).astype(np.uint8)
        pred_kps_256.append(len(sift.detect(cv2.cvtColor(pred_u8, cv2.COLOR_RGB2GRAY), None)))

        # Native resolution (pad to multiple of 4)
        arr_nat = np.array(rgb_native, dtype=np.uint8, copy=True)
        raw_kps_native.append(len(sift.detect(cv2.cvtColor(arr_nat, cv2.COLOR_RGB2GRAY), None)))
        h, w = arr_nat.shape[:2]
        x_nat = torch.from_numpy(arr_nat).permute(2, 0, 1)[None].to(device).float().div_(255.0)
        pad_r = (-w) % 4
        pad_b = (-h) % 4
        if pad_r or pad_b:
            x_nat = torch.nn.functional.pad(x_nat, (0, pad_r, 0, pad_b), mode="reflect")
        p_nat = model(x_nat).float().clamp(0.0, 1.0)[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
        p_nat_u8 = np.rint(p_nat * 255.0).clip(0, 255).astype(np.uint8)
        pred_kps_native.append(len(sift.detect(cv2.cvtColor(p_nat_u8, cv2.COLOR_RGB2GRAY), None)))

    result = {
        "dataset": str(args.dataset_dir),
        "count": len(paths),
        "checkpoint": str(args.checkpoint),
        "mean_256": {
            "original": float(np.mean(raw_kps_256)),
            "enhanced": float(np.mean(pred_kps_256)),
        },
        "mean_native": {
            "original": float(np.mean(raw_kps_native)),
            "enhanced": float(np.mean(pred_kps_native)),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
