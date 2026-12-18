"""Cross-dataset zero-shot generalization evaluation (e.g., UIEB-trained model -> LSUI/UFO/EUVP-s/EUVP-d)."""

import argparse
import csv
import json
from pathlib import Path

import torch

from src.eval_model import evaluate_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--source-dataset", type=str, default="UIEB")
    p.add_argument("--target-datasets", nargs="+", default=["LSUI", "UFO", "EUVP-s", "EUVP-d"])
    p.add_argument("--split", choices=("val", "test"), default="test")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("cache"))
    p.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p.add_argument("--split-sha", type=Path, default=Path("baseline_a0/split_sha256.json"))
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in args.target_datasets:
        sub_out = args.out_dir / f"{args.source_dataset}_to_{ds}"
        res = evaluate_checkpoint(
            dataset=ds,
            checkpoint_path=args.checkpoint,
            out_dir=sub_out,
            cache_root=args.cache_root,
            manifests_dir=args.manifests_dir,
            split_sha_json=args.split_sha,
            device=device,
            split=args.split,
        )
        rows.append(
            {
                "source": args.source_dataset,
                "target": ds,
                "split": args.split,
                "psnr": res["psnr"],
                "ssim": res["ssim"],
                "ssim5": res.get("ssim5", ""),
                "mse": res["mse"],
                "lpips_vgg": res.get("lpips_vgg", ""),
                "uciqe": res.get("uciqe", ""),
                "uiqm": res.get("uiqm", ""),
            }
        )

    (args.out_dir / "cross_dataset_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (args.out_dir / "cross_dataset_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved cross-dataset summary to {args.out_dir / 'cross_dataset_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
