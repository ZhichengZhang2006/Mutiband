"""Generate publication-ready visual comparison & interpretability grids for CRGNet.

Columns for real-world NR scenes (CH60 / U45 / EUVP):
    [Raw | Baseline (DM-OBNet v10_d) | CRGNet J_rad | CRGNet Final | Reliability r(x) | Gate g_enh(x)]
Columns for paired scenes (UIEB / UFO / LSUI):
    [Raw | Baseline (DM-OBNet v10_d) | CRGNet Final | Ground Truth | Reliability r(x) | Gate g_enh(x)]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.models import build_model


def load_model(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu")
    m = build_model(ck["model_kwargs"]).to(device).eval()
    m.load_state_dict(ck["model"], strict=True)
    return m


def tensor_to_pil(t: torch.Tensor, sz: int = 256) -> Image.Image:
    arr = (t.squeeze(0).detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr).resize((sz, sz), Image.BICUBIC)


def scalar_heat_to_pil(t: torch.Tensor, sz: int = 256) -> Image.Image:
    """Turbo-like perceptual heatmap for mean spatial map in [0, 1]."""
    v = t.squeeze(0).detach().float().mean(dim=0).clamp(0.0, 1.0).cpu().numpy()
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = (np.stack((r, g, b), axis=-1) * 255.0).round().astype(np.uint8)
    return Image.fromarray(rgb).resize((sz, sz), Image.BICUBIC)


def save_labeled_grid(rows_imgs, col_titles, out_path: Path, sz: int = 256, pad: int = 4):
    n_rows = len(rows_imgs)
    n_cols = len(col_titles)
    header_h = 26
    w_tot = n_cols * sz + (n_cols + 1) * pad
    h_tot = header_h + n_rows * sz + (n_rows + 1) * pad
    canvas = Image.new("RGB", (w_tot, h_tot), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for c, title in enumerate(col_titles):
        draw.text((pad + c * (sz + pad) + 8, 6), title, fill=(235, 240, 248))
    for r, row in enumerate(rows_imgs):
        for c, im in enumerate(row):
            canvas.paste(im, (pad + c * (sz + pad), header_h + pad + r * (sz + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved {out_path} ({n_rows}x{n_cols})", flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--crgnet-ckpt", type=Path, required=True)
    p.add_argument("--baseline-ckpt", type=Path, default=Path("runs/dm_obnet_v10_d/UIEB/s42/best.pt"))
    p.add_argument("--dataset-root", type=Path, default=Path("/home/user/UnderWaterDataset"))
    p.add_argument("--out-dir", type=Path, default=Path("vis_paper"))
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ours = load_model(args.crgnet_ckpt, device)
    base = load_model(args.baseline_ckpt, device) if args.baseline_ckpt.is_file() else None

    for ds, indices in (("CH60", [0, 8, 16, 28, 40, 52]), ("U45", [0, 7, 15, 23, 31, 40])):
        ds_dir = args.dataset_root / ds
        files = sorted(f for f in ds_dir.rglob("*") if f.is_file() and f.suffix.lower() in (".png", ".jpg", ".jpeg"))
        chosen = [files[i] for i in indices if i < len(files)]
        rows = []
        for f in chosen:
            pil = Image.open(f).convert("RGB").resize((args.size, args.size), Image.BICUBIC)
            x = torch.from_numpy(np.array(pil)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            out, aux = ours(x, return_aux=True)
            row = [pil]
            if base is not None:
                row.append(tensor_to_pil(base(x), args.size))
            j_rad = aux.get("j_rad")
            if j_rad is not None:
                row.append(tensor_to_pil(j_rad, args.size))
            row.append(tensor_to_pil(out, args.size))
            r_map = aux.get("r_map")
            if r_map is not None:
                row.append(tensor_to_pil(r_map, args.size))
            g_enh = aux.get("g_enh")
            if g_enh is not None:
                row.append(scalar_heat_to_pil(g_enh, args.size))
            rows.append(row)

        titles = ["Raw"]
        if base is not None:
            titles.append("DM-OBNet v10_d")
        if rows and len(rows[0]) >= (5 if base else 4):
            titles.append("CRGNet J_rad (RB-OF)")
        titles.append("CRGNet Final")
        titles.append("Reliability r(x) RGB")
        titles.append("Strength Gate g_enh(x)")
        save_labeled_grid(rows, titles[: len(rows[0])], args.out_dir / f"paper_grid_{ds}.png", sz=args.size)


if __name__ == "__main__":
    main()
