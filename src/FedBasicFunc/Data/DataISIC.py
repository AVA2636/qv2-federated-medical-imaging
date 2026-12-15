from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from FedBasicFunc.Data.DataFundus import read_image


ISIC_SITES = ('site_A', 'site_B', 'site_C', 'site_D')


def read_isic_split(root, site, split):
    site_root = Path(root) / split / site
    image_root = site_root / 'images'
    mask_root = site_root / 'masks'
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(f'Missing ISIC split directory: {site_root}')
    samples = []
    for image_path in sorted(image_root.glob('*.jpg')):
        mask_path = mask_root / f'{image_path.stem}_segmentation.png'
        if not mask_path.is_file():
            raise FileNotFoundError(f'Missing ISIC mask: {mask_path}')
        samples.append((image_path, mask_path))
    if not samples:
        raise FileNotFoundError(
            f'No ISIC samples found for {site} {split} under {root}'
        )
    return samples


class ISICTrainDataset(Dataset):
    site = None

    def __init__(self, args):
        self.args = args
        self.samples = read_isic_split(args.datapath, self.site, 'train')
        self.transform = A.Compose([
            A.Resize(352, 352),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(),
            ToTensorV2(),
        ])

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        image = read_image(image_path, cv2.IMREAD_COLOR)
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(
                f'Cannot read ISIC pair: {image_path}, {mask_path}'
            )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = (mask > 0).astype(np.float32)
        pair = self.transform(image=image, mask=mask)
        return pair['image'], pair['mask']

    def __len__(self):
        return len(self.samples)


class DataISICA(ISICTrainDataset):
    site = 'site_A'


class DataISICB(ISICTrainDataset):
    site = 'site_B'


class DataISICC(ISICTrainDataset):
    site = 'site_C'


class DataISICD(ISICTrainDataset):
    site = 'site_D'
