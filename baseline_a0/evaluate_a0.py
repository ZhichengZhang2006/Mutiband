"""Evaluate locked A0 weights on the original floating RGB test protocol."""
import csv
import os
from pathlib import Path

import numpy as np
import torch

from data_local import CachedPairs
from metrics_local import nr_metrics, paired_metrics
from original_model import MultibandEnhancer
from runtime_local import sha, write_json

METRICS = ('psnr', 'ssim', 'uciqe', 'uiqm', 'lpips_vgg')


def csv_atomic(path, records):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(temporary, path)


def lpips_metric(device):
    from importlib.metadata import version

    import pyiqa

    metric = pyiqa.create_metric('lpips-vgg', device=device).eval()
    hub = Path(torch.hub.get_dir())
    weights = (hub / 'checkpoints/vgg16-397923af.pth',
               hub / 'pyiqa/LPIPS_v0.1_vgg-a78928a0.pth')
    return metric, {'id': 'pyiqa:lpips-vgg', 'version': version('pyiqa'),
                    'lpips_version': '0.1',
                    'weights_sha256': {p.name: sha(p) for p in weights}}


@torch.inference_mode()
def evaluate(dataset, checkpoint, output, selected, device, lpips, lpips_info, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    expected = (dataset, selected['seed'], 'A0', 'real', smoke)
    config = state['config']
    actual = tuple(config[k] for k in ('dataset', 'seed', 'variant', 'mode', 'smoke'))
    if actual != expected or state['epoch'] != selected['stage_epoch']:
        raise ValueError(f'Wrong evaluation checkpoint: {checkpoint}')
    if sha(checkpoint) != selected['checkpoint_sha256']:
        raise ValueError('Validation-selected checkpoint changed before evaluation')
    manifest = Path('manifests') / dataset / 'test.csv'
    if sha(manifest) != selected['test_manifest_sha256']:
        raise ValueError('Test manifest changed after model selection')
    model = MultibandEnhancer().to(device).eval()
    model.load_state_dict(state['model'], strict=True)
    with manifest.open(encoding='utf-8', newline='') as stream:
        ids = [r['id'] for r in csv.DictReader(stream)]
    data = CachedPairs(dataset, 'test')
    if len(data) != len(ids):
        raise ValueError('Test cache count differs from the frozen split')
    if smoke:
        ids = ids[:2]
    records = []
    for i, image_id in enumerate(ids):
        raw, target = data.batch([i], device)
        prediction = model(raw).float().clamp(0, 1)
        if not bool(torch.isfinite(prediction).all()):
            raise FloatingPointError(f'Non-finite A0 output for {dataset}/{image_id}')
        image = prediction[0].permute(1, 2, 0).cpu().numpy()
        reference = target[0].permute(1, 2, 0).cpu().numpy()
        paired, nr = paired_metrics(image, reference), nr_metrics(image)
        row = dict(id=image_id, psnr=paired['psnr'], ssim=paired['ssim'],
                   uciqe=nr['uciqe_lab_unit_v1'], uiqm=nr['uiqm_block10_v1'],
                   lpips_vgg=float(lpips(prediction, target).item()))
        if not all(np.isfinite(row[k]) for k in METRICS):
            raise FloatingPointError(f'Non-finite score for {dataset}/{image_id}')
        records.append(row)
    csv_atomic(output / 'per_image.csv', records)
    result = {**selected, 'dataset': dataset, 'test_count': len(records), 'smoke': smoke,
              'mean': {k: float(np.mean([r[k] for r in records])) for k in METRICS},
              'per_image_sha256': sha(output / 'per_image.csv'), 'lpips': lpips_info,
              'protocol': {'prediction': '256x256 Pillow bilinear, RGB FP32, clamp [0,1], no quantization',
                           'ssim': 'Gaussian11 sigma 1.5, population covariance',
                           'uciqe': 'historical normalized Lab', 'uiqm': 'historical RGB Block10',
                           'aggregation': 'mean of per-image scores'}}
    write_json(output / 'summary.json', result)
    print(dataset, selected['seed'], 'TEST', result['mean'], flush=True)
    return result
