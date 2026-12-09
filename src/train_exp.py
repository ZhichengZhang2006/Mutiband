"""Training script for DM-OBNet and ablation variants."""

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data_cache import CachedPairs, verify_manifests
from src.eval_model import evaluate_checkpoint
from src.losses import PhaseOperatorLoss
from src.metrics import profile_model
from src.models import DMOBNet


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_val_psnr(model: torch.nn.Module, val_data: CachedPairs, device: torch.device, batch_size: int = 16) -> float:
    model.eval()
    total_psnr = 0.0
    total_n = 0
    n = len(val_data)
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        raw, tgt = val_data.batch(idx, device)
        pred = model(raw).float().clamp(0.0, 1.0)
        mse = (pred - tgt.float()).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        total_psnr += float((-10.0 * mse.log10()).sum().item())
        total_n += len(idx)
    return total_psnr / max(total_n, 1)


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, raw_model: torch.nn.Module, decay: float):
    for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
        p_ema.data.lerp_(p_raw.data, 1.0 - decay)


def build_lr_lambda(epochs: int, warmup_epochs: int, min_ratio: float):
    def lr_fn(epoch_idx: int):
        # epoch_idx starts at 0
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            return float(epoch_idx + 1) / float(warmup_epochs)
        progress = (epoch_idx - warmup_epochs) / max(1, epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    return lr_fn


def train(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_num_threads(4)

    verify_manifests(args.manifests_dir, args.split_sha, [args.dataset])
    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    model_kwargs = {
        "width": args.width,
        "num_bins": args.num_bins,
        "max_affine_delta": args.max_affine_delta,
        "max_band_gain": args.max_band_gain,
        "use_dual_manifold": not args.no_dual_manifold,
        "use_water_film": not args.no_water_film,
        "use_coarse_fft": not args.no_coarse_fft,
        "use_cascade": not args.no_cascade,
        "use_directional": not args.no_directional,
        "band_type": args.band_type,
    }
    model = DMOBNet(**model_kwargs).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    eff = profile_model(model, device, size=256)
    print(f"[{args.exp_name}/{args.dataset}/s{args.seed}] Model params={eff['params']} ({eff['params_M']}M), gmacs={eff['gmacs']}, rt={eff['runtime_s_per_img']}s", flush=True)

    criterion = PhaseOperatorLoss(
        w_log_mse=args.w_log_mse,
        w_charb=args.w_charb,
        w_ssim5=args.w_ssim5,
        w_ssim11=args.w_ssim11,
        w_edge=args.w_edge,
        w_amp=args.w_amp,
        w_phase=args.w_phase,
        w_j1=args.w_j1,
        w_op_tv=args.w_op_tv,
        w_perc=args.w_perc,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(args.epochs, args.warmup_epochs, args.min_lr / args.lr)
    )

    train_data = CachedPairs(args.dataset, "train", cache_root=args.cache_root)
    val_data = CachedPairs(args.dataset, "val", cache_root=args.cache_root)

    run_dir = args.out_root / args.exp_name / args.dataset / f"s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "model_kwargs": model_kwargs, "efficiency": eff}, indent=2),
        encoding="utf-8",
    )

    best_raw_psnr = -1.0
    best_ema_psnr = -1.0
    best_overall_psnr = -1.0
    history = []

    n_train = len(train_data)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    if args.smoke:
        args.epochs = 1
        steps_per_epoch = min(steps_per_epoch, 4)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_train)
        loss_sum = 0.0
        steps_done = 0

        for step_idx in range(steps_per_epoch):
            batch_idx = perm[step_idx * args.batch_size : (step_idx + 1) * args.batch_size]
            if len(batch_idx) == 0:
                continue
            raw, tgt = train_data.batch(batch_idx, device, rng=rng, aug=args.aug)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred, aux = model(raw, return_aux=True)
            loss = criterion(pred, tgt, raw, aux)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step_idx}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema_model, model, args.ema_decay)
            loss_sum += float(loss.detach().item())
            steps_done += 1

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_sec = time.perf_counter() - t0

        raw_psnr = eval_val_psnr(model, val_data, device)
        ema_psnr = eval_val_psnr(ema_model, val_data, device)
        avg_loss = loss_sum / max(steps_done, 1)

        if raw_psnr > best_raw_psnr:
            best_raw_psnr = raw_psnr
            torch.save({"epoch": epoch, "val_psnr": raw_psnr, "source": "raw", "model_kwargs": model_kwargs, "model": model.state_dict()}, run_dir / "best_raw.pt")
        if ema_psnr > best_ema_psnr:
            best_ema_psnr = ema_psnr
            torch.save({"epoch": epoch, "val_psnr": ema_psnr, "source": "ema", "model_kwargs": model_kwargs, "model": ema_model.state_dict()}, run_dir / "best_ema.pt")

        if max(raw_psnr, ema_psnr) > best_overall_psnr:
            if ema_psnr >= raw_psnr:
                best_overall_psnr = ema_psnr
                best_state = {"epoch": epoch, "val_psnr": ema_psnr, "source": "ema", "model_kwargs": model_kwargs, "model": ema_model.state_dict()}
            else:
                best_overall_psnr = raw_psnr
                best_state = {"epoch": epoch, "val_psnr": raw_psnr, "source": "raw", "model_kwargs": model_kwargs, "model": model.state_dict()}
            torch.save(best_state, run_dir / "best.pt")

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "val_psnr_raw": round(raw_psnr, 5),
            "val_psnr_ema": round(ema_psnr, 5),
            "best_val_psnr": round(best_overall_psnr, 5),
            "lr": cur_lr,
            "seconds": round(train_sec, 2),
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[{args.dataset} ep {epoch:03d}/{args.epochs:03d}] loss={avg_loss:.4f} | val_raw={raw_psnr:.4f} | val_ema={ema_psnr:.4f} | best={best_overall_psnr:.4f} | lr={cur_lr:.2e} | {train_sec:.1f}s",
                flush=True,
            )

    torch.save({"epoch": args.epochs, "model_kwargs": model_kwargs, "model": model.state_dict(), "ema_model": ema_model.state_dict()}, run_dir / "last.pt")
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    if args.eval_after:
        evaluate_checkpoint(
            dataset=args.dataset,
            checkpoint_path=run_dir / "best.pt",
            out_dir=run_dir / "eval",
            cache_root=args.cache_root,
            manifests_dir=args.manifests_dir,
            split_sha_json=args.split_sha,
            device=device,
            smoke=args.smoke,
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="dm_obnet_v1")
    p.add_argument("--dataset", required=True, choices=("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--aug", action="store_true", default=True)
    p.add_argument("--no-aug", dest="aug", action="store_false")

    # Model options
    p.add_argument("--width", type=int, default=56)
    p.add_argument("--num-bins", type=int, default=8)
    p.add_argument("--max-affine-delta", type=float, default=2.0)
    p.add_argument("--max-band-gain", type=float, default=2.0)
    p.add_argument("--no-dual-manifold", action="store_true")
    p.add_argument("--no-water-film", action="store_true")
    p.add_argument("--no-coarse-fft", action="store_true")
    p.add_argument("--no-cascade", action="store_true")
    p.add_argument("--no-directional", action="store_true")
    p.add_argument("--band-type", default="atrous", choices=("atrous", "pool"))

    # Loss options
    p.add_argument("--w-log-mse", type=float, default=1.0)
    p.add_argument("--w-charb", type=float, default=2.0)
    p.add_argument("--w-ssim5", type=float, default=0.4)
    p.add_argument("--w-ssim11", type=float, default=0.4)
    p.add_argument("--w-edge", type=float, default=1.0)
    p.add_argument("--w-amp", type=float, default=0.05)
    p.add_argument("--w-phase", type=float, default=0.05)
    p.add_argument("--w-j1", type=float, default=0.15)
    p.add_argument("--w-op-tv", type=float, default=0.01)
    p.add_argument("--w-perc", type=float, default=0.0)

    # Paths & flags
    p.add_argument("--cache-root", type=Path, default=Path("cache"))
    p.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p.add_argument("--split-sha", type=Path, default=Path("baseline_a0/split_sha256.json"))
    p.add_argument("--out-root", type=Path, default=Path("runs"))
    p.add_argument("--eval-after", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
