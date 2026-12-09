"""Explicit local splits, original-image audit, and lossless resized RGB caches."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

DATA_ROOT = Path('D:/DataSet/UnderWaterDataset')
PAIRED = ('UIEB', 'LSUI', 'UFO', 'EUVP-s', 'EUVP-d')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def index(folder):
    result = {}
    for path in sorted(folder.rglob('*')):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            key = path.relative_to(folder).with_suffix('').as_posix()
            if key in result:
                raise ValueError(f'Duplicate stem {folder}/{key}')
            result[key] = path
    if not result:
        raise FileNotFoundError(f'Dataset is missing or empty: {folder}')
    return result


def inspect(item):
    key, source, target = item
    images = [rgb(source)] + ([rgb(target)] if target else [])
    row = {'id': key, 'input': source.as_posix(), 'target': target.as_posix() if target else ''}
    for name, image in zip(('input', 'target'), images):
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        row[name + '_hash'] = digest
        row[name + '_size'] = list(image.size)
    return row


def prepare(name):
    output = Path('manifests') / name
    marker = output / 'audit.json'
    if marker.exists():
        return json.loads(marker.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    paired = name in PAIRED
    folder = DATA_ROOT / ('CH60' if name == 'C60' else name)
    seen = {'id': {}, 'input_hash': {}, 'target_hash': {}}
    report = {'dataset': name, 'counts': {}, 'removed': [], 'geometry': 'Pillow bilinear 256x256',
              'limitations': 'Decoded RGB equality audit. Scene labels and near-duplicate video frames unverified.'}
    for split in (('test', 'val', 'train') if paired else ('test',)):
        source = index(folder / split / 'input' if paired else folder / split)
        target = index(folder / split / 'GT') if paired else {}
        if paired and source.keys() != target.keys():
            raise ValueError(f'Unpaired filenames in {name}/{split}')
        with ThreadPoolExecutor(max_workers=4) as executor:
            rows = list(executor.map(inspect, ((key, path, target.get(key)) for key, path in source.items())))
        keep = []
        for row in rows:
            mismatch = paired and row['input_size'] != row['target_size']
            expected_ufo = name == 'UFO' and row['input_size'] == [320, 240] and row['target_size'] == [640, 480]
            if mismatch and not expected_ufo:
                raise ValueError(f'Unexplained paired geometry {name}/{row}')
            reasons = [key for key, known in seen.items() if row.get(key) in known]
            if reasons:
                report['removed'].append({'split': split, 'id': row['id'], 'reasons': reasons})
            else:
                keep.append(row)
        if not keep:
            raise ValueError(f'Empty audited split {name}/{split}')
        # Update after the whole split. Retain within-split duplicates and report counts.
        for row in keep:
            for key in seen:
                if row.get(key):
                    seen[key][row[key]] = split
        manifest = output / (split + '.csv')
        with manifest.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(keep[0]))
            writer.writeheader()
            writer.writerows(keep)
        cache = Path('cache') / name
        cache.mkdir(parents=True, exist_ok=True)
        for field in ('input', 'target') if paired else ('input',):
            temporary = cache / f'{split}_{field}.partial.npy'
            array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8,
                                             shape=(len(keep), 256, 256, 3))
            def resize(row):
                return np.asarray(rgb(row[field]).resize((256, 256), Image.Resampling.BILINEAR))
            with ThreadPoolExecutor(max_workers=4) as executor:
                for i, value in enumerate(executor.map(resize, keep)):
                    array[i] = value
            array.flush()
            del array
            temporary.replace(cache / f'{split}_{field}.npy')
        report['counts'][split] = {'original': len(rows), 'retained': len(keep),
                                    'unique_input': len({r['input_hash'] for r in keep})}
    marker.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Data ready {name}: {report["counts"]}', flush=True)
    return report


class CachedPairs:
    def __init__(self, dataset, split):
        folder = Path('cache') / dataset
        self.inputs = np.load(folder / f'{split}_input.npy', mmap_mode='r')
        self.targets = np.load(folder / f'{split}_target.npy', mmap_mode='r')

    def __len__(self):
        return len(self.inputs)

    def batch(self, indices, device, flips=None):
        arrays = [np.array(value[indices], copy=True) for value in (self.inputs, self.targets)]
        if flips is not None:
            for value in arrays:
                value[flips] = value[flips, :, ::-1, :]
        return tuple(torch.from_numpy(value).permute(0, 3, 1, 2).to(device).float().div_(255)
                     for value in arrays)
