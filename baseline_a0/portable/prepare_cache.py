"""Rebuild caches on Linux using the unchanged v3.0 manifests and verify RGB hashes."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def decode(row, field, root):
    relative = row[field].split('/UnderWaterDataset/', 1)[1]
    with Image.open(root / relative) as opened:
        im = ImageOps.exif_transpose(opened).convert('RGB')
    digest = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
    if digest != row[field + '_hash']:
        raise ValueError(f'Decoded RGB differs from the archived split: {relative}')
    small = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
    dhash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), 'big')
    return np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR)), dhash


def close_pairs(records, threshold=4, limit=100):
    buckets = defaultdict(list)
    # Five disjoint chunks guarantee a shared chunk within Hamming distance four.
    chunks = (13, 13, 13, 13, 12)
    examples, count = [], 0
    for split, field, name, code in records:
        candidates = set()
        shift = 0
        for i, width in enumerate(chunks):
            key = (field, i, (code >> shift) & ((1 << width) - 1))
            candidates.update(buckets[key])
            buckets[key].append((split, name, code))
            shift += width
        for old_split, old_name, old_code in sorted(candidates):
            distance = bin(code ^ old_code).count('1')
            if old_split != split and distance <= threshold:
                count += 1
                if len(examples) < limit:
                    examples.append([field, old_split, old_name, split, name, distance])
    return {'cross_split_candidates': count, 'examples': examples, 'max_hamming': threshold}


def prepare(dataset, root, workers):
    cache = Path('cache') / dataset
    cache.mkdir(parents=True, exist_ok=True)
    records, splits = [], {}
    known = defaultdict(dict)
    for split in ('train', 'val', 'test'):
        path = Path('manifests') / dataset / (split + '.csv')
        if not path.exists() and dataset in ('U45', 'C60'):
            continue
        with path.open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'Empty or duplicate pair IDs: {path}')
        splits[split] = {'count': len(rows), 'manifest_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for field in ('input', 'target') if rows[0]['target'] else ('input',):
            target = cache / f'{split}_{field}.npy'
            temp = target.with_suffix('.partial.npy')
            mem = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=(len(rows), 256, 256, 3))
            # Bound the outstanding decoded images on the older Python environment.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for begin in range(0, len(rows), 64):
                    block = rows[begin:begin + 64]
                    for offset, (image, code) in enumerate(pool.map(lambda r: decode(r, field, root), block)):
                        row = block[offset]
                        digest = row[field + '_hash']
                        seen = known[field].setdefault(digest, split)
                        if seen != split:
                            raise ValueError(f'Exact RGB overlap across splits: {dataset} {field} {row["id"]}')
                        mem[begin + offset] = image
                        records.append((split, field, row['id'], code))
            mem.flush()
            del mem
            os.replace(temp, target)
    review = close_pairs(records)
    value = {'dataset': dataset, 'splits': splits, 'rgb_hashes_verified': True,
             'near_duplicate_screen': review, 'scene_ids': 'Unverified: source does not supply scene mapping',
             'scope': 'Historical split for continuation. Perceptual hash candidates require visual confirmation.'}
    temp = cache / 'v31_audit.tmp'
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temp, cache / 'v31_audit.json')
    print(dataset, {k: v['count'] for k, v in splits.items()}, review['cross_split_candidates'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('datasets', nargs='+')
    args = parser.parse_args()
    for name in args.datasets:
        prepare(name, args.data_root, workers=6)
