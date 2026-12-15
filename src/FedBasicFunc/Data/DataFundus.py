from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from FedBasicFunc.Data.SmallSample import deterministic_subsample


FUNDUS_SITES = ('CHASEDB1', 'DRIVE', 'STARE')


def read_image(path, flags):
    """Read paths containing non-ASCII characters on Windows as well as Linux."""
    encoded = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(encoded, flags)


def read_fundus_split(root, site, split):
    """Read one site split and resolve entries relative to the site folder."""
    root = Path(root)
    site_root = root / site
    split_files = [site_root / f'{"train" if split == "train_only" else split}.txt']
    if split == 'train':
        # The preserved validation copy separates the paper's training set into
        # train/val. Both belong to training for the published 21/20/15 split.
        split_files.append(site_root / 'val.txt')

    samples = []
    for split_file in split_files:
        if not split_file.is_file():
            continue
        for line in split_file.read_text(encoding='utf-8').splitlines():
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) < 2:
                raise ValueError(f'Invalid fundus split line in {split_file}: {line}')
            samples.append((site_root / fields[0], site_root / fields[1]))
    if not samples:
        raise FileNotFoundError(f'No samples found for {site} {split} under {root}')
    return samples


class FundusTrainDataset(Dataset):
    site = None

    def __init__(self, args):
        self.args = args
        split = 'train_only' if getattr(args, 'fundus_train_only', 0) else 'train'
        all_samples = read_fundus_split(args.datapath, self.site, split)
        site_offset = FUNDUS_SITES.index(self.site) * 10000
        self.samples = deterministic_subsample(
            all_samples, float(args.sample_ratio), int(args.sample_seed),
            site_offset=site_offset,
        )
        self.transform = A.Compose([
            A.Normalize(),
            A.Resize(352, 352),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            ToTensorV2(),
        ], seed=int(getattr(args, 'seed', args.sample_seed)) + site_offset)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]
        image = read_image(image_path, cv2.IMREAD_COLOR)
        label = read_image(label_path, cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(f'Cannot read fundus pair: {image_path}, {label_path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = (label > 0).astype(np.float32)
        pair = self.transform(image=image, mask=label)
        return pair['image'], pair['mask']

    def __len__(self):
        return len(self.samples)


class DataFundusCHASEDB1(FundusTrainDataset):
    site = 'CHASEDB1'


class DataFundusDRIVE(FundusTrainDataset):
    site = 'DRIVE'


class DataFundusSTARE(FundusTrainDataset):
    site = 'STARE'
