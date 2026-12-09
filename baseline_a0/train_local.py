"""Full-batch experiment runner with epoch-atomic checkpoints and strict resume."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from data_local import CachedPairs
from objectives import GradientBalance
from optical_data import synthetic_group
from orm_model import build_model
from runtime_local import environment, save, seed_all, sha, source_hashes, write_json
from train_core import train_step


@torch.inference_mode()
def validate(model, data, device):
    model.eval()
    scores = []
    for start in range(0, len(data), 8):
        raw, target = data.batch(np.arange(start, min(start + 8, len(data))), device)
        pred = model(raw).float().clamp(0, 1)
        mse = (pred - target).square().mean((1, 2, 3)).clamp_min(1e-12)
        scores.extend((-10 * mse.log10()).tolist())
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--variant', required=True)
    parser.add_argument('--mode', choices=('real', 'no_stat', 'stat', 'simplified'), default='real')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=64)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--init', type=Path)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_all(args.seed)
    device = torch.device('cuda')
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config['run'] = str(args.run)
    config['init'] = str(args.init) if args.init else None
    sources = source_hashes()
    hashes = {split: sha(Path('manifests') / args.dataset / (split + '.csv')) for split in ('train', 'val')}
    train, val = (CachedPairs(args.dataset, split) for split in ('train', 'val'))
    model = build_model(args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=4e-5)
    balancer = GradientBalance().to(device) if args.mode in ('stat', 'simplified') else None
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=True, map_location='cpu')['model'], strict=True)
    start, best, best_epoch, records = 0, -1e6, 0, []
    checkpoint_path = run / 'last.pt'
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
        if checkpoint['config'] != config or checkpoint['sources'] != sources or checkpoint['manifests'] != hashes:
            raise ValueError('Resume configuration, source or manifest has changed')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        if balancer is not None:
            balancer.load_state_dict(checkpoint['balancer'])
        torch.set_rng_state(checkpoint['rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        records = checkpoint['history']
        start, best, best_epoch = checkpoint['epoch'], checkpoint['best_psnr'], checkpoint['best_epoch']
    write_json(run / 'metadata.json', {'config': config, 'environment': environment(), 'sources': sources,
                                      'manifests': hashes, 'train_count': len(train), 'val_count': len(val),
                                      'parameters': sum(p.numel() for p in model.parameters()),
                                      'initialized_from_sha256': sha(args.init) if args.init else None})
    for epoch in range(start, args.epochs):
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(args.seed + epoch * 100003)
        order = rng.permutation(len(train))
        steps = math.ceil(len(train) / 8)
        if args.smoke:
            steps = 2
        logs = []
        for step in range(steps):
            count = 8 if args.mode == 'real' else 6
            indices = order[(np.arange(count) + step * count) % len(order)]
            raw, target = train.batch(indices, device, rng.random(count) < 0.5)
            synthetic = None
            if args.mode != 'real':
                ref = order[(step * 7 + 123) % len(order):][:1]
                _, synthetic_target = train.batch(ref, device)
                # The same tuple is reproducible regardless of whether statistical supervision is active.
                with torch.random.fork_rng(devices=[0]):
                    torch.manual_seed(args.seed * 10000019 + epoch * 100003 + step)
                    torch.cuda.manual_seed_all(args.seed * 10000019 + epoch * 100003 + step)
                    synthetic = synthetic_group(synthetic_target, model.kind, model.levels,
                                                axis='noise' if step % 2 == 0 else 'medium')
            result = train_step(model, optimizer, raw, target, balancer=balancer,
                                synthetic=synthetic, use_stat=args.mode in ('stat', 'simplified'),
                                simplified=args.mode == 'simplified', amp=True)
            logs.append(result)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - began
        validation_start = time.perf_counter()
        if args.smoke:
            raw, target = val.batch(np.arange(min(2, len(val))), device)
            with torch.inference_mode():
                score = float((-10 * (model(raw).clamp(0, 1)-target).square().mean((1,2,3)).clamp_min(1e-12).log10()).mean())
        else:
            score = validate(model, val, device)
        torch.cuda.synchronize()
        val_seconds = time.perf_counter() - validation_start
        improved = score > best
        if improved:
            best, best_epoch = score, epoch + 1
        record = {'epoch': epoch + 1, 'train_loss': float(np.mean([r['loss'] for r in logs])),
                  'val_psnr': score, 'lr': optimizer.param_groups[0]['lr'],
                  'train_seconds': train_seconds, 'val_seconds': val_seconds,
                  'steps': steps, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}
        records.append(record)
        scheduler.step()
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'balancer': balancer.state_dict() if balancer else None,
                      'epoch': epoch + 1, 'best_psnr': best, 'best_epoch': best_epoch, 'config': config,
                      'manifests': hashes, 'sources': sources, 'rng': torch.get_rng_state(),
                      'cuda_rng': torch.cuda.get_rng_state_all(), 'history': records, 'smoke': args.smoke}
        save(checkpoint_path, checkpoint)
        if improved:
            save(run / 'best.pt', checkpoint)
        with (run / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        # Per-step losses and actual gradient norms are kept alongside epoch summaries.
        write_json(run / f'epoch_{epoch+1:03d}_objectives.json', logs)
        print(f'{args.dataset} {args.variant}/{args.mode} seed={args.seed} epoch={epoch+1}/{args.epochs} '
              f'loss={record["train_loss"]:.6f} valPSNR={score:.4f} best={best:.4f}@{best_epoch} '
              f'train={train_seconds:.1f}s val={val_seconds:.1f}s', flush=True)
    write_json(run / 'summary.json', {'epochs': args.epochs, 'best_psnr': best, 'best_epoch': best_epoch,
                                      'smoke': args.smoke, 'checkpoint_sha256': sha(run / 'best.pt')})


if __name__ == '__main__':
    main()
