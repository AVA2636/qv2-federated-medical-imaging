#!/usr/bin/env python3
"""Describe deterministic polyp subsets without loading a training model."""

import argparse
import json
import random
from pathlib import Path

import cv2


def describe_site(root, site, seed, offset, ratio):
    image_dir = root / 'Public_5/train/image' / f'site_{site}'
    mask_dir = root / 'Public_5/train/mask' / f'site_{site}'
    names = sorted(path.name for path in image_dir.iterdir() if path.is_file())
    count = max(1, int(round(len(names) * ratio)))
    selected = sorted(random.Random(seed + offset).sample(names, count))
    samples = []
    for name in selected:
        mask = cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_dir / name)
        samples.append({
            'name': name,
            'foreground_fraction': float((mask > 127).mean()),
        })
    fractions = [item['foreground_fraction'] for item in samples]
    return {
        'population': len(names),
        'count': count,
        'foreground_mean': sum(fractions) / len(fractions),
        'foreground_min': min(fractions),
        'foreground_max': max(fractions),
        'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--ratio', type=float, default=0.01)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    args = parser.parse_args()
    result = {}
    for seed in (int(value) for value in args.seeds.split(',')):
        result[seed] = {
            'CVC': describe_site(
                args.data_root, 'CVC', seed, 0, args.ratio
            ),
            'KVA': describe_site(
                args.data_root, 'KVA', seed, 10000, args.ratio
            ),
        }
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
