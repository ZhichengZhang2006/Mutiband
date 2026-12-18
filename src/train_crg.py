"""Unified training & independent validation/NR screening script for CRGNet."""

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
from src.eval_nr import evaluate_nr
from src.losses import CRGLoss, GaussianSSIM11, local_ssim_5
from src.metrics import profile_model
from src.models import build_model


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_val_metrics(model: torch.nn.Module, val_data: CachedPairs, ssim11_fn: GaussianSSIM11, device: torch.device, batch_size: int = 16):
    model.eval()
    total_psnr = 0.0
    total_ssim5 = 0.0
    total_ssim11 = 0.0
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
        total_ssim11 += float(ssim11_fn(pred, tgt_f).item()) * len(idx)
        total_n += len(idx)
    denom = max(total_n, 1)
    return total_psnr / denom, total_ssim5 / denom, total_ssim11 / denom, total_mse / denom


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, raw_model: torch.nn.Module, decay: float):
    for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
        p_ema.data.lerp_(p_raw.data, 1.0 - decay)


def apply_paired_mixup(raw: torch.Tensor, tgt: torch.Tensor, rng: np.random.Generator):
    """Paired convex MixUp preserving pixel-wise physical alignment."""
    if raw.shape[0] < 2:
        return raw, tgt
    lam = float(rng.beta(0.4, 0.4))
    perm = torch.roll(torch.arange(raw.shape[0], device=raw.device), shifts=1)
    return lam * raw + (1.0 - lam) * raw[perm], lam * tgt + (1.0 - lam) * tgt[perm]


def apply_paired_cutmix(raw: torch.Tensor, tgt: torch.Tensor, rng: np.random.Generator):
    b, _, h, w = raw.shape
    if b < 2:
        return raw, tgt
    area_frac = float(rng.uniform(0.10, 0.30))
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
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    verify_manifests(args.manifests_dir, args.split_sha, [args.dataset])
    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    model_kwargs = {
        "arch": "crgnet",
        "c0": args.c0,
        "c1": args.c1,
        "c2": args.c2,
        "c3": args.c3,
        "enc_blocks": [int(x) for x in args.enc_blocks.split(",")],
        "mid_blocks": args.mid_blocks,
        "dec_blocks": [int(x) for x in args.dec_blocks.split(",")],
        "ref_blocks": args.ref_blocks,
        "film_dim": args.film_dim,
        "cre_hidden": args.cre_hidden,
        "bilat_width": args.bilat_width,
        "num_bins": args.num_bins,
        "ffn_expand": args.ffn_expand,
        "drop_path": args.drop_path,
        "delta_scale": args.delta_scale,
        "use_cre": not args.no_cre,
        "use_bilateral": not args.no_bilateral,
        "use_rcr": not args.no_rcr,
        "use_aesc": not args.no_aesc,
        "use_coarse_fft": not args.no_coarse_fft,
    }

    model = build_model(model_kwargs).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    eff = profile_model(model, device, size=256)
    print(
        f"[{args.exp_name}/{args.dataset}/s{args.seed}] "
        f"params={eff['params']} ({eff['params_M']}M), gmacs={eff['gmacs']}, "
        f"rt={eff['runtime_s_per_img']}s ({eff['throughput_fps']} FPS), vram={eff['peak_vram_mb']}MB",
        flush=True,
    )

    criterion = CRGLoss(
        w_charb=args.w_charb,
        w_mse=args.w_mse,
        w_log_mse=args.w_log_mse,
        log_eps=args.log_eps,
        w_ssim=args.w_ssim,
        w_edge=args.w_edge,
        w_fft=args.w_fft,
        w_perc=args.w_perc,
        w_lab=args.w_lab,
        w_rel=args.w_rel,
        w_rad=args.w_rad,
        w_rel_tv=args.w_rel_tv,
        w_op_tv=args.w_op_tv,
        rel_gamma=args.rel_gamma,
    ).to(device)
    ssim11_fn = GaussianSSIM11(3).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=build_lr_lambda(args.epochs, args.warmup_epochs, args.min_lr / args.lr)
    )

    train_data = CachedPairs(args.dataset, "train", cache_root=args.cache_root)
    val_data = CachedPairs(args.dataset, "val", cache_root=args.cache_root)

    run_dir = args.out_root / args.exp_name / args.dataset / f"s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "model_kwargs": model_kwargs,
                "efficiency": eff,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_raw_score = -1e9
    best_ema_score = -1e9
    best_overall_score = -1e9
    history = []

    n_train = len(train_data)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    aug_stop_epoch = int(args.aug_stop_frac * args.epochs)
    if args.smoke:
        args.epochs = 1
        steps_per_epoch = min(steps_per_epoch, 4)
        aug_stop_epoch = 1

    start_epoch = 1
    global_step = 0
    resume_ckpt = run_dir / "last.pt"
    if args.resume and resume_ckpt.is_file():
        ck = torch.load(resume_ckpt, map_location="cpu")
        if ck.get("model_kwargs") == model_kwargs and "optimizer" in ck:
            model.load_state_dict(ck["model"], strict=True)
            if "ema_model" in ck:
                ema_model.load_state_dict(ck["ema_model"], strict=True)
            optimizer.load_state_dict(ck["optimizer"])
            if "scheduler" in ck:
                scheduler.load_state_dict(ck["scheduler"])
            start_epoch = int(ck.get("epoch", 0)) + 1
            global_step = int(ck.get("global_step", 0))
            best_raw_score = float(ck.get("best_raw_score", -1e9))
            best_ema_score = float(ck.get("best_ema_score", -1e9))
            best_overall_score = float(ck.get("best_overall_score", -1e9))
            history = list(ck.get("history", []))
            print(
                f"[RESUME {args.exp_name}/{args.dataset}/s{args.seed}] "
                f"resuming from epoch {start_epoch}/{args.epochs} (best={best_overall_score:.4f})",
                flush=True,
            )

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(n_train)
        loss_sum = 0.0
        steps_done = 0

        for step_idx in range(steps_per_epoch):
            batch_idx = perm[step_idx * args.batch_size : (step_idx + 1) * args.batch_size]
            if len(batch_idx) == 0:
                continue
            use_strong_aug = epoch <= aug_stop_epoch
            cur_crop_prob = args.crop_prob if use_strong_aug else 0.0
            raw, tgt = train_data.batch(
                batch_idx,
                device,
                rng=rng,
                aug=args.aug,
                crop_prob=cur_crop_prob,
                crop_min_scale=args.crop_min_scale,
            )
            if use_strong_aug:
                u = rng.random()
                if args.mixup_prob > 0.0 and u < args.mixup_prob:
                    raw, tgt = apply_paired_mixup(raw, tgt, rng)
                elif args.cutmix_prob > 0.0 and u < (args.mixup_prob + args.cutmix_prob):
                    raw, tgt = apply_paired_cutmix(raw, tgt, rng)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                pred, aux = model(raw, return_aux=True)
            loss = criterion(pred, tgt, raw, aux)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step_idx}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()

            global_step += 1
            eff_decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_model, model, eff_decay)
            loss_sum += float(loss.detach().item())
            steps_done += 1

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_sec = time.perf_counter() - t0

        raw_psnr, raw_s5, raw_s11, raw_mse = eval_val_metrics(model, val_data, ssim11_fn, device)
        ema_psnr, ema_s5, ema_s11, ema_mse = eval_val_metrics(ema_model, val_data, ssim11_fn, device)
        avg_loss = loss_sum / max(steps_done, 1)

        raw_score = raw_psnr + args.val_ssim_weight * raw_s11 - args.val_mse_weight * raw_mse
        ema_score = ema_psnr + args.val_ssim_weight * ema_s11 - args.val_mse_weight * ema_mse

        if raw_score > best_raw_score:
            best_raw_score = raw_score
            torch.save(
                {
                    "epoch": epoch,
                    "val_psnr": raw_psnr,
                    "val_ssim5": raw_s5,
                    "val_ssim11": raw_s11,
                    "val_mse": raw_mse,
                    "val_score": raw_score,
                    "source": "raw",
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                },
                run_dir / "best_raw.pt",
            )
        if ema_score > best_ema_score:
            best_ema_score = ema_score
            torch.save(
                {
                    "epoch": epoch,
                    "val_psnr": ema_psnr,
                    "val_ssim5": ema_s5,
                    "val_ssim11": ema_s11,
                    "val_mse": ema_mse,
                    "val_score": ema_score,
                    "source": "ema",
                    "model_kwargs": model_kwargs,
                    "model": ema_model.state_dict(),
                },
                run_dir / "best_ema.pt",
            )

        if ema_score >= raw_score and ema_score > best_overall_score:
            best_overall_score = ema_score
            torch.save(
                {
                    "epoch": epoch,
                    "val_psnr": ema_psnr,
                    "val_ssim5": ema_s5,
                    "val_ssim11": ema_s11,
                    "val_mse": ema_mse,
                    "val_score": ema_score,
                    "source": "ema",
                    "model_kwargs": model_kwargs,
                    "model": ema_model.state_dict(),
                },
                run_dir / "best.pt",
            )
        elif raw_score > best_overall_score:
            best_overall_score = raw_score
            torch.save(
                {
                    "epoch": epoch,
                    "val_psnr": raw_psnr,
                    "val_ssim5": raw_s5,
                    "val_ssim11": raw_s11,
                    "val_mse": raw_mse,
                    "val_score": raw_score,
                    "source": "raw",
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                },
                run_dir / "best.pt",
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "val_psnr_raw": round(raw_psnr, 5),
                "val_psnr_ema": round(ema_psnr, 5),
                "val_ssim11_ema": round(ema_s11, 5),
                "val_ssim5_ema": round(ema_s5, 5),
                "val_mse_ema": round(ema_mse, 3),
                "best_val_score": round(best_overall_score, 5),
                "lr": cur_lr,
                "seconds": round(train_sec, 2),
            }
        )
        if epoch % 5 == 0 or epoch == args.epochs:
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_raw_score": best_raw_score,
                    "best_ema_score": best_ema_score,
                    "best_overall_score": best_overall_score,
                    "history": history,
                    "model_kwargs": model_kwargs,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                },
                run_dir / "last.pt",
            )
            with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[{args.dataset} ep {epoch:03d}/{args.epochs:03d}] loss={avg_loss:.4f} | "
                f"val_ema: PSNR={ema_psnr:.4f} SSIM11={ema_s11:.4f} MSE={ema_mse:.2f} | "
                f"raw={raw_psnr:.4f} | best={best_overall_score:.4f} | lr={cur_lr:.2e} | {train_sec:.1f}s",
                flush=True,
            )

    if history:
        with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    # Always evaluate exact independent VAL metrics for candidate screening
    evaluate_checkpoint(
        dataset=args.dataset,
        checkpoint_path=run_dir / "best.pt",
        out_dir=run_dir / "eval_val",
        cache_root=args.cache_root,
        manifests_dir=args.manifests_dir,
        split_sha_json=args.split_sha,
        device=device,
        smoke=args.smoke,
        split="val",
    )

    if args.eval_nr:
        evaluate_nr(
            checkpoint_path=run_dir / "best.pt",
            dataset_root=args.dataset_root,
            datasets=tuple(args.nr_datasets),
            out_dir=run_dir / "nr_exact",
            mambacue_dir=args.mambacue_dir,
            device=device,
            save_preds=args.save_nr_preds,
        )

    if args.eval_test:
        evaluate_checkpoint(
            dataset=args.dataset,
            checkpoint_path=run_dir / "best.pt",
            out_dir=run_dir / "eval",
            cache_root=args.cache_root,
            manifests_dir=args.manifests_dir,
            split_sha_json=args.split_sha,
            device=device,
            smoke=args.smoke,
            split="test",
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="crgnet_v16")
    p.add_argument("--dataset", required=True, choices=("UIEB", "LSUI", "UFO", "EUVP-s", "EUVP-d"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=140)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--ema-decay", type=float, default=0.997)
    p.add_argument("--aug", action="store_true", default=True)
    p.add_argument("--no-aug", dest="aug", action="store_false")
    p.add_argument("--crop-prob", type=float, default=0.35)
    p.add_argument("--crop-min-scale", type=float, default=0.80)
    p.add_argument("--mixup-prob", type=float, default=0.0)
    p.add_argument("--cutmix-prob", type=float, default=0.0)
    p.add_argument("--aug-stop-frac", type=float, default=0.75)

    # Validation selection weights
    p.add_argument("--val-ssim-weight", type=float, default=10.0)
    p.add_argument("--val-mse-weight", type=float, default=0.003)

    # Architecture (CRGNet v16 <= 0.80M default)
    p.add_argument("--c0", type=int, default=24)
    p.add_argument("--c1", type=int, default=48)
    p.add_argument("--c2", type=int, default=76)
    p.add_argument("--c3", type=int, default=104)
    p.add_argument("--enc-blocks", type=str, default="2,2,2")
    p.add_argument("--mid-blocks", type=int, default=2)
    p.add_argument("--dec-blocks", type=str, default="2,2,2")
    p.add_argument("--ref-blocks", type=int, default=1)
    p.add_argument("--film-dim", type=int, default=32)
    p.add_argument("--cre-hidden", type=int, default=24)
    p.add_argument("--bilat-width", type=int, default=56)
    p.add_argument("--num-bins", type=int, default=8)
    p.add_argument("--ffn-expand", type=int, default=1)
    p.add_argument("--drop-path", type=float, default=0.04)
    p.add_argument("--delta-scale", type=float, default=0.65)
    p.add_argument("--no-cre", action="store_true")
    p.add_argument("--no-bilateral", action="store_true")
    p.add_argument("--no-rcr", action="store_true")
    p.add_argument("--no-aesc", action="store_true")
    p.add_argument("--no-coarse-fft", action="store_true")

    # Clean 5-term CRGLoss weights
    p.add_argument("--w-charb", type=float, default=1.5)
    p.add_argument("--w-mse", type=float, default=5.0)
    p.add_argument("--w-log-mse", type=float, default=0.12)
    p.add_argument("--log-eps", type=float, default=1e-3)
    p.add_argument("--w-ssim", type=float, default=2.0)
    p.add_argument("--w-edge", type=float, default=0.0)
    p.add_argument("--w-fft", type=float, default=0.06)
    p.add_argument("--w-perc", type=float, default=0.055)
    p.add_argument("--w-lab", type=float, default=0.30)
    p.add_argument("--w-rel", type=float, default=0.20)
    p.add_argument("--w-rad", type=float, default=0.50)
    p.add_argument("--w-rel-tv", type=float, default=0.01)
    p.add_argument("--w-op-tv", type=float, default=0.01)
    p.add_argument("--rel-gamma", type=float, default=4.0)

    # Paths & eval flags
    p.add_argument("--cache-root", type=Path, default=Path("cache"))
    p.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p.add_argument("--split-sha", type=Path, default=Path("baseline_a0/split_sha256.json"))
    p.add_argument("--out-root", type=Path, default=Path("runs"))
    p.add_argument("--dataset-root", type=Path, default=Path("/home/user/UnderWaterDataset"))
    p.add_argument("--mambacue-dir", type=Path, default=Path("/home/user/MambaCue"))
    p.add_argument("--eval-nr", action="store_true")
    p.add_argument("--nr-datasets", nargs="+", default=["CH60", "U45", "EUVP"])
    p.add_argument("--save-nr-preds", action="store_true")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
