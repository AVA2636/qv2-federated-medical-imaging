#!/usr/bin/env python3
"""Prepare the official six-site prostate MRI data for 2.5D FL training."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


SITES = ('BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL')
SPLIT_SEED = 'multisite-prostate-patient-split-v1-20261121'


def case_id(path):
    return path.name.removesuffix('.nii.gz')


def split_cases(site, cases):
    ranked = sorted(cases, key=lambda name: hashlib.sha256(
        f'{SPLIT_SEED}/{site}/{name}'.encode('utf-8')
    ).hexdigest())
    test_count = max(2, math.ceil(len(ranked) * 0.2))
    test = sorted(ranked[:test_count])
    train = sorted(ranked[test_count:])
    return train, test


def find_pairs(site_root):
    files = sorted(site_root.glob('*.nii.gz'))
    images = [path for path in files if 'segmentation' not in path.name.lower()]
    pairs = []
    by_lower = {path.name.lower(): path for path in files}
    for image in images:
        stem = case_id(image)
        label = by_lower.get(f'{stem}_segmentation.nii.gz'.lower())
        if label is None:
            raise FileNotFoundError(f'Missing label for {image}')
        pairs.append((stem, image, label))
    return pairs


def prepare_case(image_path, label_path, output_root):
    import nibabel as nib

    image = np.asarray(nib.load(image_path).dataobj, dtype=np.float32)
    mask = np.asarray(nib.load(label_path).dataobj)
    if image.shape != mask.shape or image.ndim != 3:
        raise ValueError(f'Shape mismatch: {image_path} {image.shape} {mask.shape}')
    mask = (mask > 0).astype(np.uint8)
    if not mask.any():
        raise ValueError(f'Empty prostate label: {label_path}')
    std = float(image.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f'Invalid intensity variance: {image_path}')
    image = ((image - float(image.mean())) / std).astype(np.float16)
    output_root.mkdir(parents=True, exist_ok=True)
    np.save(output_root / 'image.npy', image, allow_pickle=False)
    np.save(output_root / 'mask.npy', mask, allow_pickle=False)
    return {
        'shape': list(image.shape),
        'positive_slices': int(mask.reshape(-1, mask.shape[2]).any(axis=0).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    payload = {
        'dataset': 'official SAML six-site prostate MRI',
        'split_id': SPLIT_SEED,
        'split_unit': 'patient',
        'split_rule': 'sha256-ranked deterministic 80/20, ceil test count',
        'sites': {},
    }
    for site in SITES:
        pairs = find_pairs(args.source_root / site)
        names = [name for name, _, _ in pairs]
        train, test = split_cases(site, names)
        metadata = {}
        for name, image, label in pairs:
            metadata[name] = prepare_case(
                image, label, args.output_root / site / 'cases' / name
            )
        site_root = args.output_root / site
        (site_root / 'train.txt').write_text(
            '\n'.join(train) + '\n', encoding='utf-8'
        )
        (site_root / 'test.txt').write_text(
            '\n'.join(test) + '\n', encoding='utf-8'
        )
        payload['sites'][site] = {
            'total_cases': len(names), 'train_cases': train,
            'test_cases': test, 'case_metadata': metadata,
        }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / 'dataset_manifest.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8'
    )
    print(json.dumps({
        site: {
            'train': len(item['train_cases']),
            'test': len(item['test_cases']),
        } for site, item in payload['sites'].items()
    }, indent=2))


if __name__ == '__main__':
    main()
