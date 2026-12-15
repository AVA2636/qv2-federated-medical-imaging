#!/usr/bin/env python3
"""Build reproducible site- and lesion-size-stratified cervical splits."""

import argparse
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


SITES = ('A', 'B', 'C', 'D')
DEFAULT_SEEDS = tuple(range(5))
STRATA_COUNT = 4


def allocate(total, bins):
    """Distribute an integer total across bins with a maximum gap of one."""
    return [total // bins + (index < total % bins) for index in range(bins)]


def foreground_fraction(path):
    mask = np.asarray(Image.open(path).convert('L'))
    return float(np.count_nonzero(mask)) / float(mask.size)


def read_site(source, site):
    root = source / 'train' / site
    if not root.is_dir():
        raise FileNotFoundError(f'missing cervical training site: {root}')
    records = []
    for image in sorted(root.glob('*.png')):
        if image.stem.endswith('_label'):
            continue
        mask = image.with_name(f'{image.stem}_label.png')
        if not mask.is_file():
            raise FileNotFoundError(f'missing mask for {image}')
        records.append({
            'name': image.name,
            'image': image,
            'mask': mask,
            'foreground_fraction': foreground_fraction(mask),
        })
    if not records:
        raise ValueError(f'no cervical training samples for site {site}')
    return records


def ranked_strata(records, count=STRATA_COUNT):
    """Create equal-frequency strata ranked by normalized mask area."""
    ranked = sorted(
        records,
        key=lambda item: (item['foreground_fraction'], item['name']),
    )
    sizes = allocate(len(ranked), count)
    parts = []
    offset = 0
    for size in sizes:
        parts.append(ranked[offset:offset + size])
        offset += size
    return parts


def select_site(parts, seed, site_index, sample_count):
    counts = allocate(sample_count, len(parts))
    selected = []
    for stratum, (part, count) in enumerate(zip(parts, counts)):
        if count > len(part):
            raise ValueError(
                f'stratum {stratum} requests {count} of {len(part)} samples'
            )
        rng = random.Random(seed + site_index * 10000 + stratum * 1000)
        for record in rng.sample(part, count):
            selected.append({**record, 'stratum': stratum})
    return sorted(selected, key=lambda item: item['name'])


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source.resolve())


def selection_digest(selected_by_site):
    lines = [
        f'{site}/{record["name"]}'
        for site in SITES
        for record in selected_by_site[site]
    ]
    return hashlib.sha256('\n'.join(lines).encode('utf-8')).hexdigest()


def populate_seed(source, output, seed, selected_by_site):
    formal = output / f'seed_{seed}' / 'formal'
    rows = []
    for site in SITES:
        for record in selected_by_site[site]:
            destination = formal / 'train' / site
            link(record['image'], destination / record['image'].name)
            link(record['mask'], destination / record['mask'].name)
            rows.append({
                'seed': seed,
                'site': site,
                'stratum': record['stratum'],
                'image': record['name'],
                'mask': record['mask'].name,
                'foreground_fraction': record['foreground_fraction'],
            })
    link(source / 'test', formal / 'test')
    csv_path = output / f'seed_{seed}' / 'selection.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def count_site(root, split, site):
    site_root = root / split / site
    if not site_root.is_dir():
        raise FileNotFoundError(f'missing cervical {split} site: {site_root}')
    images = [
        path for path in site_root.glob('*.png')
        if not path.stem.endswith('_label')
    ]
    masks = list(site_root.glob('*_label.png'))
    if len(images) != len(masks):
        raise ValueError(
            f'unpaired {split}/{site}: images={len(images)} masks={len(masks)}'
        )
    return len(images)


def build_dataset(source, output, ratio, seeds, overwrite=False):
    if not 0 < ratio < 1:
        raise ValueError('ratio must be in (0, 1)')
    if output.exists():
        if not overwrite:
            raise FileExistsError(f'output already exists: {output}')
        shutil.rmtree(output)

    inventory = {site: read_site(source, site) for site in SITES}
    test_counts = {site: count_site(source, 'test', site) for site in SITES}
    sample_counts = {
        site: max(1, int(round(len(inventory[site]) * ratio)))
        for site in SITES
    }
    if min(sample_counts.values()) < STRATA_COUNT:
        raise ValueError(
            'each site must retain at least one sample per lesion-size stratum'
        )
    strata = {
        site: ranked_strata(inventory[site])
        for site in SITES
    }
    manifest = {
        'version': 1,
        'source': str(source),
        'sampling_unit': '2d_slice',
        'patient_mapping_available': False,
        'ratio': ratio,
        'sites': list(SITES),
        'source_train_counts': {
            site: len(inventory[site]) for site in SITES
        },
        'official_test_counts': test_counts,
        'sample_counts': sample_counts,
        'stratification': (
            'site_then_ranked_mask_foreground_fraction_quartile'
        ),
        'test_policy': 'official_test_unchanged',
        'unused_training_policy': 'excluded_not_tested',
        'seeds': {},
    }
    for seed in seeds:
        selected = {
            site: select_site(strata[site], seed, site_index, sample_counts[site])
            for site_index, site in enumerate(SITES)
        }
        populate_seed(source, output, seed, selected)
        manifest['seeds'][str(seed)] = {
            'sha256': selection_digest(selected),
            'sites': {
                site: {
                    'count': len(selected[site]),
                    'stratum_counts': [
                        sum(record['stratum'] == index for record in selected[site])
                        for index in range(STRATA_COUNT)
                    ],
                    'images': [record['name'] for record in selected[site]],
                }
                for site in SITES
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8'
    )
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--ratio', type=float, default=0.05)
    parser.add_argument('--seeds', default=','.join(map(str, DEFAULT_SEEDS)))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error('--seeds must contain unique non-negative integers')
    manifest = build_dataset(
        args.source.resolve(), args.output.resolve(), args.ratio, seeds,
        overwrite=args.overwrite,
    )
    print(
        f'created {args.output.resolve()} seeds={list(seeds)} '
        f'counts={manifest["sample_counts"]}'
    )


if __name__ == '__main__':
    main()
