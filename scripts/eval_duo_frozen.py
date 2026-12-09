"""Evaluate downstream DUO object detection with a frozen raw-trained YOLOv8n detector.

Follows /home/user/orm_joint_v4_20261203/research_tools/detection_components.py:
- Reads frozen DUO validation manifest (/home/user/orm_joint_v4_20261203/duo_validation)
- Verifies RGB sha256 integrity
- Runs native-resolution enhancer (pad to multiple of 4, reflect) -> uint8 RGB -> JPEG quality 95 subsampling 0
- Evaluates frozen v8n_raw.pt at imgsz=640, conf=0.001, iou=0.7, max_det=300
- Computes Ultralytics precision/recall/mAP50/mAP50:95 and COCOeval stats.
"""

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from src.models import DMOBNet


def encode_jpeg95(image_01: np.ndarray) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(np.rint(np.clip(image_01, 0.0, 1.0) * 255.0).astype(np.uint8)).save(
        buf, format="JPEG", quality=95, subsampling=0
    )
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--resource-dir", type=Path, default=Path("/home/user/orm_joint_v4_20261203/duo_validation"))
    p.add_argument("--weights", type=Path, default=Path("/home/user/orm_joint_v4_20261203/detector_resources/v8n_raw.pt"))
    p.add_argument("--vendor-dir", type=Path, default=Path("/home/user/orm_joint_v4_20261203/vendor"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if args.vendor_dir.is_dir():
        sys.path.insert(0, str(args.vendor_dir))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    cfg_dir = args.out_json.parent / "yolo_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(cfg_dir)

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import YOLO

    torch.set_num_threads(4)
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = DMOBNet(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    detector = YOLO(str(args.weights))

    manifest = json.loads((args.resource_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["rows"][: args.limit]
    ground = {
        "images": [],
        "annotations": [],
        "categories": manifest["categories"],
        "info": {"description": "DUO validation"},
        "licenses": [],
    }
    preds = {"raw_encoded": [], "enhanced": []}

    img_dir = args.out_json.parent / "duo_tmp"
    for arm in ("raw_encoded", "enhanced"):
        (img_dir / arm / "images").mkdir(parents=True, exist_ok=True)
        (img_dir / arm / "labels").mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        image = np.asarray(Image.open(args.resource_dir / "images" / row["filename"]).convert("RGB"))
        rgb_hash = hashlib.sha256(str((image.shape[1], image.shape[0])).encode() + image.tobytes()).hexdigest()
        if rgb_hash != row["rgb_hash"]:
            raise ValueError(f"DUO image hash mismatch at {row['filename']}")
        h, w = image.shape[:2]
        image_id = row["image_id"]
        ground["images"].append({"id": image_id, "width": w, "height": h, "file_name": row["filename"]})
        label_lines = []
        for cat, cx, cy, bw, bh in row["labels"]:
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
            ground["annotations"].append(
                {
                    "id": len(ground["annotations"]) + 1,
                    "image_id": image_id,
                    "category_id": int(cat) + 1,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
            label_lines.append(f"{int(cat)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        label_txt = "\n".join(label_lines) + ("\n" if label_lines else "")

        src = image.astype(np.float32) / 255.0
        x = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)[None].to(device).float() / 255.0
        pad_r, pad_b = (-w) % 4, (-h) % 4
        x_pad = F.pad(x, (0, pad_r, 0, pad_b), mode="reflect") if (pad_r or pad_b) else x
        out = model(x_pad).float().clamp(0.0, 1.0)[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()

        views = {"raw_encoded": encode_jpeg95(src), "enhanced": encode_jpeg95(out)}
        stem = Path(row["filename"]).stem
        for arm, arr in views.items():
            Image.fromarray(arr).save(img_dir / arm / "images" / f"{stem}.jpg", quality=95, subsampling=0)
            (img_dir / arm / "labels" / f"{stem}.txt").write_text(label_txt, encoding="utf-8")
            res = detector.predict(
                np.ascontiguousarray(arr[..., ::-1]),
                device=args.device,
                imgsz=640,
                conf=0.001,
                iou=0.7,
                max_det=300,
                verbose=False,
                save=False,
            )[0]
            for box, sc, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                preds[arm].append(
                    {
                        "image_id": image_id,
                        "category_id": int(cls) + 1,
                        "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                        "score": float(sc),
                    }
                )
        if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
            print(f"[DUO] {idx + 1}/{len(rows)}", flush=True)

    gt_path = args.out_json.parent / "duo_gt.json"
    gt_path.write_text(json.dumps(ground), encoding="utf-8")
    coco = COCO(str(gt_path))
    summary = {"checkpoint": str(args.checkpoint), "weights": str(args.weights), "images": len(rows)}

    for arm in ("raw_encoded", "enhanced"):
        yaml_path = img_dir / arm / "data.yaml"
        names_dict = "\n".join(f"  {c['id'] - 1}: {c['name']}" for c in manifest["categories"])
        yaml_path.write_text(
            f"path: {(img_dir / arm).as_posix()}\ntrain: images\nval: images\nnames:\n{names_dict}\n",
            encoding="utf-8",
        )
        val_res = detector.val(
            data=str(yaml_path),
            split="val",
            imgsz=640,
            conf=0.001,
            iou=0.7,
            device=args.device,
            verbose=False,
            plots=False,
        )
        rd = val_res.results_dict
        arm_dict = {
            "precision": float(rd.get("metrics/precision(B)", 0.0)),
            "recall": float(rd.get("metrics/recall(B)", 0.0)),
            "map50": float(rd.get("metrics/mAP50(B)", 0.0)),
            "map50_95": float(rd.get("metrics/mAP50-95(B)", 0.0)),
        }
        if preds[arm]:
            ev = COCOeval(coco, coco.loadRes(preds[arm]), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            arm_dict["coco_map50_95"] = float(ev.stats[0])
            arm_dict["coco_map50"] = float(ev.stats[1])
        summary[arm] = arm_dict

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
