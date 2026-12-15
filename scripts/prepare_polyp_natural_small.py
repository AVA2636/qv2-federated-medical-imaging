#!/usr/bin/env python3
"""Build reproducible site- and lesion-size-stratified small polyp splits."""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


SITES = ('CVC', 'KVA')
DEFAULT_SEEDS = tuple(range(5))


def foreground_fraction(path):
    mask = np.asarray(Image.open(path).convert('L'))
    return float(np.count_nonzero(mask)) / float(mask.size)


def strata(source, site):
    image_root = source / 'Public_5/train/image' / f'site_{site}'
    mask_root = source / 'Public_5/train/mask' / f'site_{site}'
    names = sorted(path.name for path in image_root.iterdir() if path.is_file())
    ranked = sorted(names, key=lambda name: (foreground_fraction(mask_root / name), name))
    return [list(part) for part in np.array_split(ranked, 4)]


def allocate(total, bins):
    return [total // bins + (index < total % bins) for index in range(bins)]


def select_site(parts, seed, site_index, sample_count, val_count):
    selected = []
    train = []
    val = []
    sample_counts = allocate(sample_count, len(parts))
    val_counts = allocate(val_count, len(parts))
    for index, (part, count, val_count) in enumerate(
            zip(parts, sample_counts, val_counts)):
        rng = random.Random(seed + site_index * 10000 + index * 1000)
        chosen = sorted(rng.sample(part, count))
        held_out = set(rng.sample(chosen, val_count))
        selected.extend(chosen)
        val.extend(name for name in chosen if name in held_out)
        train.extend(name for name in chosen if name not in held_out)
    return sorted(train), sorted(val), sorted(selected)


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source.resolve())


def populate_train(source, root, selections):
    for site, names in selections.items():
        for kind in ('image', 'mask'):
            for name in names:
                link(
                    source / 'Public_5/train' / kind / f'site_{site}' / name,
                    root / 'Public_5/train' / kind / f'site_{site}' / name,
                )
    link(
        source / 'Public_5/train/train_mean_std.csv',
        root / 'Public_5/train/train_mean_std.csv',
    )


def populate_validation(source, root, selections):
    image_root = root / 'Public_5/test/CVC_KVA/images'
    mask_root = root / 'Public_5/test/CVC_KVA/masks'
    rows = []
    for site, names in selections.items():
        paper_site = 'CVC-300' if site == 'CVC' else 'Kvasir'
        for name in names:
            linked_name = f'{site}__{name}'
            link(source / 'Public_5/train/image' / f'site_{site}' / name,
                 image_root / linked_name)
            link(source / 'Public_5/train/mask' / f'site_{site}' / name,
                 mask_root / linked_name)
            rows.append((paper_site, linked_name, 0))
    csv_path = root / 'Public_5/test/test_mean.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        csv.writer(handle).writerows(rows)


def populate_official_test(source, root):
    test_root = root / 'Public_5/test'
    test_root.mkdir(parents=True, exist_ok=True)
    link(source / 'Public_5/test/CVC_KVA', test_root / 'CVC_KVA')
    link(source / 'Public_5/test/test_mean.csv', test_root / 'test_mean.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cvc-count', type=int, default=30)
    parser.add_argument('--kva-count', type=int, default=30)
    parser.add_argument('--val-fraction', type=float, default=0.2)
    parser.add_argument('--seeds', default=','.join(map(str, DEFAULT_SEEDS)))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error('--seeds must contain unique non-negative integers')
    if min(args.cvc_count, args.kva_count) < 8:
        parser.error('each site needs at least eight images for four strata')
    if not 0 < args.val_fraction < 0.5:
        parser.error('--val-fraction must be in (0, 0.5)')
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        if not args.overwrite:
            raise SystemExit(f'output already exists: {output}')
        shutil.rmtree(output)
    site_strata = {site: strata(source, site) for site in SITES}
    site_counts = {'CVC': args.cvc_count, 'KVA': args.kva_count}
    val_counts = {
        site: max(4, int(round(count * args.val_fraction)))
        for site, count in site_counts.items()
    }
    manifest = {
        'source': str(source), 'site_counts': site_counts,
        'validation_counts': val_counts,
        'stratification': 'site_then_mask_foreground_fraction_quartile',
        'seeds': {},
    }
    for seed in seeds:
        split = {}
        for site_index, site in enumerate(SITES):
            train, val, formal = select_site(
                site_strata[site], seed, site_index,
                site_counts[site], val_counts[site],
            )
            split[site] = {'train': train, 'val': val, 'formal': formal}
        validation_root = output / f'seed_{seed}' / 'validation'
        formal_root = output / f'seed_{seed}' / 'formal'
        populate_train(source, validation_root,
                       {site: split[site]['train'] for site in SITES})
        populate_validation(source, validation_root,
                            {site: split[site]['val'] for site in SITES})
        populate_train(source, formal_root,
                       {site: split[site]['formal'] for site in SITES})
        populate_official_test(source, formal_root)
        manifest['seeds'][str(seed)] = split
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8'
    )
    print(
        f'created {output}: {len(seeds)} seeds, '
        f'CVC={site_counts["CVC"]} (val={val_counts["CVC"]}), '
        f'KVA={site_counts["KVA"]} (val={val_counts["KVA"]})'
    )


if __name__ == '__main__':
    main()
