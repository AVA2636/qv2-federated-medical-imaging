import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedBasicFunc.Data.DataFundus import (
    DataFundusCHASEDB1,
    DataFundusDRIVE,
    DataFundusSTARE,
    read_fundus_split,
)


EXPECTED = {'CHASEDB1': (21, 7), 'DRIVE': (20, 20), 'STARE': (15, 5)}


def _make_site(root, site, train_count, test_count):
    site_root = root / site
    (site_root / 'image').mkdir(parents=True)
    (site_root / 'label').mkdir()
    train_lines, val_lines, test_lines = [], [], []
    for index in range(train_count + test_count):
        image_name = f'image/{index:03d}.png'
        label_name = f'label/{index:03d}.png'
        cv2.imencode('.png', np.zeros((8, 8, 3), np.uint8))[1].tofile(
            site_root / image_name
        )
        cv2.imencode('.png', np.zeros((8, 8), np.uint8))[1].tofile(
            site_root / label_name
        )
        line = f'{image_name} {label_name}\n'
        if index < train_count - 2:
            train_lines.append(line)
        elif index < train_count:
            val_lines.append(line)
        else:
            test_lines.append(line)
    (site_root / 'train.txt').write_text(''.join(train_lines), encoding='utf-8')
    (site_root / 'val.txt').write_text(''.join(val_lines), encoding='utf-8')
    (site_root / 'test.txt').write_text(''.join(test_lines), encoding='utf-8')


def test_published_split_counts_and_no_overlap(tmp_path):
    for site, (train_count, test_count) in EXPECTED.items():
        _make_site(tmp_path, site, train_count, test_count)
        train = read_fundus_split(tmp_path, site, 'train')
        test = read_fundus_split(tmp_path, site, 'test')
        assert len(train) == train_count
        assert len(test) == test_count
        assert {pair[0] for pair in train}.isdisjoint(pair[0] for pair in test)


def test_three_client_datasets_use_full_training_split(tmp_path):
    for site, (train_count, test_count) in EXPECTED.items():
        _make_site(tmp_path, site, train_count, test_count)
    args = SimpleNamespace(
        datapath=str(tmp_path), sample_ratio=1.0, sample_seed=0
    )
    datasets = [
        DataFundusCHASEDB1(args),
        DataFundusDRIVE(args),
        DataFundusSTARE(args),
    ]
    assert [len(dataset) for dataset in datasets] == [21, 20, 15]
    image, label = datasets[0][0]
    assert tuple(image.shape) == (3, 352, 352)
    assert tuple(label.shape) == (352, 352)


def test_fundus_stratified_subsampling_is_deterministic(tmp_path):
    for site, (train_count, test_count) in EXPECTED.items():
        _make_site(tmp_path, site, train_count, test_count)
    args = SimpleNamespace(
        datapath=str(tmp_path), sample_ratio=0.4, sample_seed=7
    )
    first = [
        DataFundusCHASEDB1(args), DataFundusDRIVE(args),
        DataFundusSTARE(args),
    ]
    second = [
        DataFundusCHASEDB1(args), DataFundusDRIVE(args),
        DataFundusSTARE(args),
    ]
    assert [len(dataset) for dataset in first] == [8, 8, 6]
    assert [dataset.samples for dataset in first] == [
        dataset.samples for dataset in second
    ]
    assert all(
        set(dataset.samples).issubset(
            set(read_fundus_split(tmp_path, dataset.site, 'train'))
        )
        for dataset in first
    )
