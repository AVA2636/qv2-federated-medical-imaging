from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from FedBasicFunc.Data.SmallSample import deterministic_subsample
from FedBasicFunc.Data.DataFundus import read_image


CERVICAL_SITES = ('A', 'B', 'C', 'D')


def read_cervical_split(root, site, split):
    site_root = Path(root) / split / site
    if not site_root.is_dir():
        raise FileNotFoundError(f'Missing cervical site directory: {site_root}')
    samples = []
    for image_path in sorted(site_root.glob('*.png')):
        if image_path.stem.endswith('_label'):
            continue
        label_path = image_path.with_name(f'{image_path.stem}_label.png')
        if not label_path.is_file():
            raise FileNotFoundError(f'Missing cervical label: {label_path}')
        samples.append((image_path, label_path))
    if not samples:
        raise FileNotFoundError(
            f'No cervical samples found for {site} {split} under {root}'
        )
    return samples


class CervicalTrainDataset(Dataset):
    site = None

    def __init__(self, args):
        self.args = args
        all_samples = read_cervical_split(args.datapath, self.site, 'train')
        site_offset = CERVICAL_SITES.index(self.site) * 10000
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
        ])

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]
        image = read_image(image_path, cv2.IMREAD_GRAYSCALE)
        label = read_image(label_path, cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(
                f'Cannot read cervical pair: {image_path}, {label_path}'
            )
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        label = (label > 0).astype(np.float32)
        pair = self.transform(image=image, mask=label)
        return pair['image'], pair['mask']

    def __len__(self):
        return len(self.samples)


class DataCervicalA(CervicalTrainDataset):
    site = 'A'


class DataCervicalB(CervicalTrainDataset):
    site = 'B'


class DataCervicalC(CervicalTrainDataset):
    site = 'C'


class DataCervicalD(CervicalTrainDataset):
    site = 'D'
