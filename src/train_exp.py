"""Training script for DM-OBNet (V1/V2) and ablation variants."""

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
from src.losses import PhaseOperatorLoss, local_ssim_5
from src.metrics import profile_model
from src.models import DMOBNet


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_val_metrics(model: torch.nn.Module, val_data: CachedPairs, device: torch.device, batch_size: int = 16):
    model.eval()
    total_psnr = 0.0
    total_ssim5 = 0.0
    total_mse = 0.0
    total_n = 0
    n = len(val_data)
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        raw, tgt = val_data.batch(idx, device)
        pred = model(raw).float().clamp(0.0, 1.0)
        tgt_f = tgt.float()
        mse_vec = (pred - tgt_f).square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
        total_psnr += float((-10.0 * mse_vec.log10()).sum().item())
        total_mse += float((mse_vec * (255.0 ** 2)).sum().item())
        total_ssim5 += float(local_ssim_5(pred, tgt_f).item()) * len(idx)
        total_n += len(idx)
    denom = max(total_n, 1)
    return total_psnr / denom, total_ssim5 / denom, total_mse / denom


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, raw_model: torch.nn.Module, decay: float):
    for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
        p_ema.data.lerp_(p_raw.data, 1.0 - decay)


def apply_paired_cutmix(raw: torch.Tensor, tgt: torch.Tensor, rng: np.random.Generator):
    """Swaps an identical random rectangular patch (10%-35% area) between shifted batch pairs."""
    b, _, h, w = raw.shape
    if b < 2:
        return raw, tgt
    area_frac = float(rng.uniform(0.10, 0.35))
    aspect = float(rng.uniform(0.5, 2.0))
    patch_h = max(8, min(h - 1, int(round(math.sqrt(area_frac * h * w * aspect)))))
    patch_w = max(8, min(w - 1, int(round(area_frac * h * w / max(patch_h, 1)))))
    y1 = int(rng.integers(0, h - patch_h + 1))
    x1 = int(rng.integers(0, w - patch_w + 1))
    perm = torch.roll(torch.arange(b, device=raw.device), shifts=1)
    raw_out = raw.clone()
    tgt_out = tgt.clone()
    raw_out[:, :, y1 : y1 + patch_h, x1 : x1 + patch_w] = raw[perm, :, y1 : y1 + patch_h, x1 : x1 + patch_w]
    tgt_out[:, :, y1 : y1 + patch_h, x1 : x1 + patch_w] = tgt[perm, :, y1 : y1 + patch_h, x1 : x1 + patch_w]
    return raw_out, tgt_out


def build_lr_lambda(epochs: int, warmup_epochs: int, min_ratio: float):
    def lr_fn(epoch_idx: int):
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

    if args.arch == "unified_v9":
        model_kwargs = {
            "arch": "unified_v9",
            "c0": args.c0,
            "c1": args.c1,
            "c2": args.c2,
            "c3": args.c3,
            "num_bins": args.num_bins,
            "film_dim": args.film_dim if args.film_dim is not None else 32,
            "max_affine_delta": args.max_affine_delta,
            "max_band_gain": args.max_band_gain,
            "use_optical_anchors": args.use_optical_anchors,
            "use_dual_manifold": not args.no_dual_manifold,
            "use_coarse_fft": not args.no_coarse_fft,
            "use_directional": not args.no_directional,
            "anchor_in_rad": args.anchor_in_rad,
        }
    else:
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
            "norm_film": not args.no_norm_film,
            "use_quad_tone": not args.no_quad_tone,
            "bound_ops": not args.no_bound_ops,
            "soft_bound_ops": args.soft_bound_ops,
            "use_half_res_bridge": not args.no_half_res_bridge,
            "width_hi": args.width_hi,
            "use_micro_res": not args.no_micro_res,
            "use_parallel_refiner": args.use_parallel_refiner,
            "refiner_width": args.refiner_width,
            "fft_bottleneck": args.fft_bottleneck,
            "refiner_guided": args.refiner_guided,
            "use_gated_blocks": args.use_gated_blocks,
            "sep_down": args.sep_down,
            "film_dim": args.film_dim,
            "u_refiner": args.u_refiner,
            "use_global_prior": args.use_global_prior,
            "use_coarse_nl": args.use_coarse_nl,
            "use_s2_nl": args.use_s2_nl,
            "hybrid_gated_refiner": args.hybrid_gated_refiner,
            "u_refiner_compact": args.u_refiner_compact,
            "full_res_head": args.full_res_head,
            "full_res_width": args.full_res_width,
            "use_optical_anchors": args.use_optical_anchors,
            "use_full_res_skip": args.use_full_res_skip,
            "num_iters": args.num_iters,
            "use_macro_unroll": args.use_macro_unroll,
            "s1_d1_blocks": args.s1_d1_blocks,
            "hi_skip_ch": args.hi_skip_ch,
            "ur_dw_kernel": args.ur_dw_kernel,
            "gated_full_head": args.gated_full_head,
        }
    model = DMOBNet(**model_kwargs).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    eff = profile_model(model, device, size=256)
    print(f"[{args.exp_name}/{args.dataset}/s{args.seed}] Model params={eff['params']} ({eff['params_M']}M), gmacs={eff['gmacs']}, rt={eff['runtime_s_per_img']}s", flush=True)

    criterion = PhaseOperatorLoss(
        w_log_mse=args.w_log_mse,
        log_eps=args.log_eps,
        w_mse=args.w_mse,
        w_charb=args.w_charb,
        w_ssim5=args.w_ssim5,
        w_ssim11=args.w_ssim11,
        w_edge=args.w_edge,
        w_amp=args.w_amp,
        w_phase=args.w_phase,
        w_j1=args.w_j1,
        w_op_tv=args.w_op_tv,
        w_perc=args.w_perc,
        w_dc=args.w_dc,
        w_lf=args.w_lf,
        w_j0=args.w_j0,
        w_lab=args.w_lab,
        w_grad=args.w_grad,
        w_iter=args.w_iter,
        w_j0_mse=args.w_j0_mse,
        perc_mode=args.perc_mode,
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

    best_raw_score = -1e9
    best_ema_score = -1e9
    best_overall_score = -1e9
    history = []

    n_train = len(train_data)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    cutmix_stop_epoch = int(0.8 * args.epochs)
    crop_stop_epoch = int(args.crop_stop_frac * args.epochs)
    if args.smoke:
        args.epochs = 1
        steps_per_epoch = min(steps_per_epoch, 4)
        cutmix_stop_epoch = 1
        crop_stop_epoch = 1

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
            cur_crop_prob = args.crop_prob if epoch <= crop_stop_epoch else 0.0
            raw, tgt = train_data.batch(batch_idx, device, rng=rng, aug=args.aug, crop_prob=cur_crop_prob, crop_min_scale=args.crop_min_scale)
            if args.cutmix_prob > 0.0 and epoch <= cutmix_stop_epoch and rng.random() < args.cutmix_prob:
                raw, tgt = apply_paired_cutmix(raw, tgt, rng)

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

        raw_psnr, raw_ssim5, _ = eval_val_metrics(model, val_data, device)
        ema_psnr, ema_ssim5, ema_mse = eval_val_metrics(ema_model, val_data, device)
        avg_loss = loss_sum / max(steps_done, 1)
        raw_score = raw_psnr + args.val_ssim_weight * raw_ssim5
        ema_score = ema_psnr + args.val_ssim_weight * ema_ssim5

        if raw_score > best_raw_score:
            best_raw_score = raw_score
            torch.save({"epoch": epoch, "val_psnr": raw_psnr, "val_ssim5": raw_ssim5, "val_score": raw_score, "source": "raw", "model_kwargs": model_kwargs, "model": model.state_dict()}, run_dir / "best_raw.pt")
        if ema_score > best_ema_score:
            best_ema_score = ema_score
            torch.save({"epoch": epoch, "val_psnr": ema_psnr, "val_ssim5": ema_ssim5, "val_score": ema_score, "source": "ema", "model_kwargs": model_kwargs, "model": ema_model.state_dict()}, run_dir / "best_ema.pt")

        if args.prefer_ema and epoch >= max(15, 3 * args.warmup_epochs):
            if ema_score > best_overall_score:
                best_overall_score = ema_score
                best_state = {"epoch": epoch, "val_psnr": ema_psnr, "val_ssim5": ema_ssim5, "val_score": ema_score, "source": "ema", "model_kwargs": model_kwargs, "model": ema_model.state_dict()}
                torch.save(best_state, run_dir / "best.pt")
        elif max(raw_score, ema_score) > best_overall_score:
            if ema_score >= raw_score:
                best_overall_score = ema_score
                best_state = {"epoch": epoch, "val_psnr": ema_psnr, "val_ssim5": ema_ssim5, "val_score": ema_score, "source": "ema", "model_kwargs": model_kwargs, "model": ema_model.state_dict()}
            else:
                best_overall_score = raw_score
                best_state = {"epoch": epoch, "val_psnr": raw_psnr, "val_ssim5": raw_ssim5, "val_score": raw_score, "source": "raw", "model_kwargs": model_kwargs, "model": model.state_dict()}
            torch.save(best_state, run_dir / "best.pt")

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "val_psnr_raw": round(raw_psnr, 5),
            "val_psnr_ema": round(ema_psnr, 5),
            "val_ssim_raw": round(raw_ssim5, 5),
            "val_ssim_ema": round(ema_ssim5, 5),
            "val_mse_ema": round(ema_mse, 3),
            "best_val_score": round(best_overall_score, 5),
            "lr": cur_lr,
            "seconds": round(train_sec, 2),
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[{args.dataset} ep {epoch:03d}/{args.epochs:03d}] loss={avg_loss:.4f} | val_raw={raw_psnr:.4f} ({raw_ssim5:.4f}) | val_ema={ema_psnr:.4f} ({ema_ssim5:.4f}) | best={best_overall_score:.4f} | lr={cur_lr:.2e} | {train_sec:.1f}s",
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
    p.add_argument("--exp-name", default="dm_obnet_v2")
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
    p.add_argument("--cutmix-prob", type=float, default=0.30)
    p.add_argument("--crop-prob", type=float, default=0.0)
    p.add_argument("--crop-min-scale", type=float, default=0.75)
    p.add_argument("--crop-stop-frac", type=float, default=0.8)
    p.add_argument("--prefer-ema", action="store_true")

    # Model options
    p.add_argument("--arch", default="legacy", choices=("legacy", "unified_v9"))
    p.add_argument("--c0", type=int, default=24)
    p.add_argument("--c1", type=int, default=40)
    p.add_argument("--c2", type=int, default=60)
    p.add_argument("--c3", type=int, default=80)
    p.add_argument("--width", type=int, default=60)
    p.add_argument("--width-hi", type=int, default=32)
    p.add_argument("--num-bins", type=int, default=8)
    p.add_argument("--max-affine-delta", type=float, default=2.0)
    p.add_argument("--max-band-gain", type=float, default=2.0)
    p.add_argument("--no-dual-manifold", action="store_true")
    p.add_argument("--no-water-film", action="store_true")
    p.add_argument("--no-coarse-fft", action="store_true")
    p.add_argument("--no-cascade", action="store_true")
    p.add_argument("--no-directional", action="store_true")
    p.add_argument("--band-type", default="atrous", choices=("atrous", "pool"))
    p.add_argument("--no-norm-film", action="store_true")
    p.add_argument("--no-quad-tone", action="store_true")
    p.add_argument("--no-bound-ops", action="store_true")
    p.add_argument("--soft-bound-ops", action="store_true")
    p.add_argument("--no-half-res-bridge", action="store_true")
    p.add_argument("--no-micro-res", action="store_true")
    p.add_argument("--use-parallel-refiner", action="store_true")
    p.add_argument("--refiner-width", type=int, default=32)
    p.add_argument("--fft-bottleneck", action="store_true")
    p.add_argument("--refiner-guided", action="store_true")
    p.add_argument("--use-gated-blocks", action="store_true")
    p.add_argument("--sep-down", action="store_true")
    p.add_argument("--film-dim", type=int, default=None)
    p.add_argument("--u-refiner", action="store_true")
    p.add_argument("--use-global-prior", action="store_true")
    p.add_argument("--use-coarse-nl", action="store_true")
    p.add_argument("--use-s2-nl", action="store_true")
    p.add_argument("--hybrid-gated-refiner", action="store_true")
    p.add_argument("--u-refiner-compact", action="store_true")
    p.add_argument("--full-res-head", action="store_true")
    p.add_argument("--full-res-width", type=int, default=16)
    p.add_argument("--use-optical-anchors", action="store_true")
    p.add_argument("--anchor-in-rad", action="store_true")
    p.add_argument("--use-full-res-skip", action="store_true")
    p.add_argument("--num-iters", type=int, default=1)
    p.add_argument("--use-macro-unroll", action="store_true")
    p.add_argument("--s1-d1-blocks", type=int, default=1)
    p.add_argument("--hi-skip-ch", type=int, default=8)
    p.add_argument("--ur-dw-kernel", type=int, default=3)
    p.add_argument("--gated-full-head", action="store_true")
    p.add_argument("--val-ssim-weight", type=float, default=0.0)

    # Loss options
    p.add_argument("--w-log-mse", type=float, default=0.5)
    p.add_argument("--log-eps", type=float, default=1e-3)
    p.add_argument("--w-mse", type=float, default=10.0)
    p.add_argument("--w-charb", type=float, default=2.0)
    p.add_argument("--w-ssim5", type=float, default=0.8)
    p.add_argument("--w-ssim11", type=float, default=1.2)
    p.add_argument("--w-edge", type=float, default=1.0)
    p.add_argument("--w-amp", type=float, default=0.08)
    p.add_argument("--w-phase", type=float, default=0.08)
    p.add_argument("--w-j1", type=float, default=0.20)
    p.add_argument("--w-op-tv", type=float, default=0.015)
    p.add_argument("--w-perc", type=float, default=0.05)
    p.add_argument("--perc-mode", default="multi", choices=("multi", "relu3_3"))
    p.add_argument("--w-dc", type=float, default=0.0)
    p.add_argument("--w-lf", type=float, default=0.0)
    p.add_argument("--w-j0", type=float, default=0.0)
    p.add_argument("--w-lab", type=float, default=0.0)
    p.add_argument("--w-grad", type=float, default=0.0)
    p.add_argument("--w-iter", type=float, default=0.0)
    p.add_argument("--w-j0-mse", type=float, default=0.0)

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
