"""Run the V2 matched A0 budget exactly, with a portable queue and pinned evaluation."""
import argparse
import csv
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import train_local
from evaluate_a0 import METRICS, csv_atomic, evaluate, lpips_metric
from runtime_local import environment, sha, source_hashes, write_json

SPLITS = ('train', 'val', 'test')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def status(phase, **details):
    data = {'phase': phase, 'utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(), **details}
    write_json('results/status.json', data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def audit(protocol):
    locked = read('split_sha256.json')
    for name, settings in protocol['datasets'].items():
        cache = Path('cache') / name
        report = read(cache / 'v31_audit.json')
        if not report['rgb_hashes_verified']:
            raise ValueError(f'Unverified source cache for {name}')
        for split, n in zip(SPLITS, settings['counts']):
            manifest = Path('manifests') / name / f'{split}.csv'
            entry = report['splits'][split]
            if entry['count'] != n or entry['manifest_sha256'] != locked[name][split] or sha(manifest) != locked[name][split]:
                raise ValueError(f'Manifest, cache audit or archived count differs for {name}/{split}')
            for field in ('input', 'target'):
                image = np.load(cache / f'{split}_{field}.npy', mmap_mode='r')
                if image.shape != (n, 256, 256, 3) or image.dtype != np.uint8:
                    raise ValueError(f'Bad cached data for {name}/{split}/{field}')
    return locked


def train_stage(dataset, seed, folder, epochs, lr, init=None, smoke=False):
    args = ['--dataset', dataset, '--variant', 'A0', '--mode', 'real', '--seed', str(seed),
            '--epochs', str(epochs), '--run', str(folder), '--lr', str(lr)]
    if init is not None:
        args += ['--init', str(init)]
    if smoke:
        args += ['--smoke']
    # Keep a single CUDA process. The archived entry point owns the model, optimizer and RNG.
    saved_argv = sys.argv
    try:
        sys.argv = ['train_local.py', *args]
        train_local.main()
    finally:
        sys.argv = saved_argv
    best, last = folder / 'best.pt', folder / 'last.pt'
    summary = read(folder / 'summary.json')
    if summary['epochs'] != epochs or summary['smoke'] != smoke or sha(best) != summary['checkpoint_sha256']:
        raise ValueError(f'Invalid training summary: {folder}')
    checkpoint = torch.load(best, map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != summary['best_epoch'] or checkpoint['best_psnr'] != summary['best_psnr']:
        raise ValueError(f'Best checkpoint and validation log disagree: {folder}')
    torch.cuda.empty_cache()
    return {'checkpoint': best, 'last': last, 'total': epochs, **summary}


def result_tables(protocol):
    trials = []
    for dataset, settings in protocol['datasets'].items():
        for seed, budget in zip(protocol['seeds'], settings['epochs']):
            path = Path('results') / dataset / f's{seed}' / 'summary.json'
            if not path.is_file():
                continue
            item = read(path)
            if item['smoke'] or item['test_count'] != settings['counts'][2] or item['epochs'] != budget:
                raise ValueError(f'Incomplete or invalid result at {path}')
            trials.append({'dataset': dataset, 'seed': seed, 'epochs': budget, 'test_count': item['test_count'],
                           'best_epoch': item['cumulative_best_epoch'], 'val_psnr': item['val_psnr'], **item['mean']})
    if trials:
        csv_atomic(Path('results/quality_by_seed.csv'), trials)
        grouped = []
        for dataset in protocol['datasets']:
            rows = [row for row in trials if row['dataset'] == dataset]
            if not rows:
                continue
            summary = {'dataset': dataset, 'seeds_done': len(rows), 'test_count': rows[0]['test_count']}
            for metric in METRICS:
                values = [row[metric] for row in rows]
                summary.update({metric + '_mean': statistics.mean(values),
                                metric + '_seed_sd': statistics.stdev(values) if len(values) > 1 else ''})
            grouped.append(summary)
        csv_atomic(Path('results/quality_summary.csv'), grouped)
    return len(trials)


def run(protocol, split_hashes, smoke):
    root = Path('smoke') if smoke else Path('runs')
    output = Path('smoke/metrics') if smoke else Path('results')
    device = torch.device('cuda:0')
    torch.set_num_threads(4)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Archived A0 training requires CUDA BF16')
    for position, seed in enumerate(protocol['seeds']):
        for dataset, settings in protocol['datasets'].items():
            train_dir = root / dataset / f's{seed}'
            score_dir = output / dataset / f's{seed}'
            budget = 1 if smoke else settings['epochs'][position]
            run_label = {'dataset': dataset, 'seed': seed, 'epochs': budget}
            if (score_dir / 'summary.json').is_file():
                old = read(score_dir / 'summary.json')
                if old['test_manifest_sha256'] != split_hashes[dataset]['test'] or old['epochs'] != budget or sha(score_dir / 'per_image.csv') != old['per_image_sha256'] or sha(old['checkpoint_path']) != old['checkpoint_sha256']:
                    raise ValueError(f'Resume found a mismatching result: {score_dir}')
                if smoke:
                    return
                continue
            status('smoke_training' if smoke else 'training', **run_label, stage='initial')
            base = train_stage(dataset, seed, train_dir / 'initial', 1 if smoke else 64, 1e-3, smoke=smoke)
            stages = [(0, base)]
            if budget == 96:
                status('training', **run_label, stage='extend_96')
                extension = train_stage(dataset, seed, train_dir / 'extend_96', 32, 8e-5, base['last'])
                if read(train_dir / 'extend_96' / 'metadata.json')['initialized_from_sha256'] != sha(base['last']):
                    raise ValueError('Extension did not start from the current initial stage endpoint')
                stages.append((64, extension))
            offset, chosen = max(stages, key=lambda entry: entry[1]['best_psnr'])
            selected = {**run_label, 'stage_epoch': chosen['best_epoch'],
                        'cumulative_best_epoch': offset + chosen['best_epoch'],
                        'val_psnr': chosen['best_psnr'], 'checkpoint_path': str(chosen['checkpoint']),
                        'checkpoint_sha256': chosen['checkpoint_sha256'],
                        'test_manifest_sha256': split_hashes[dataset]['test']}
            write_json(score_dir / 'selection.json', selected)
            status('smoke_testing' if smoke else 'testing', **run_label)
            metric, info = lpips_metric(device)
            evaluate(dataset, chosen['checkpoint'], score_dir, selected, device, metric, info, smoke)
            del metric
            torch.cuda.empty_cache()
            if smoke:
                return
            result_tables(protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    protocol = read('protocol.json')
    try:
        hashes = audit(protocol)
        if not args.smoke:
            write_json('results/provenance.json', {'git_commit': os.environ['A0_SOURCE_COMMIT'],
                       'environment': environment(), 'sources': source_hashes(),
                       'protocol_sha256': sha('protocol.json'), 'manifests': hashes})
        run(protocol, hashes, args.smoke)
        if args.smoke:
            status('smoke_complete')
        else:
            n = result_tables(protocol)
            if n != len(protocol['datasets']) * len(protocol['seeds']):
                raise ValueError(f'Formal queue returned only {n} results')
            status('complete', tests_completed=n)
    except Exception as error:
        status('failed', error=repr(error), smoke=args.smoke)
        raise


if __name__ == '__main__':
    main()
