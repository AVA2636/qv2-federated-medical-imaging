from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


PROSTATE_SITES = ('BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL')


def read_prostate_split(root, site, split):
    site_root = Path(root) / site
    split_file = site_root / f'{split}.txt'
    if not split_file.is_file():
        raise FileNotFoundError(f'Missing prostate split: {split_file}')
    cases = [line.strip() for line in split_file.read_text(
        encoding='utf-8').splitlines() if line.strip()]
    if not cases:
        raise ValueError(f'Empty prostate split: {split_file}')
    return [site_root / 'cases' / case for case in cases]


def adjacent_slices(volume, index):
    last = volume.shape[2] - 1
    indices = (max(0, index - 1), index, min(last, index + 1))
    return np.stack([volume[:, :, value] for value in indices], axis=-1)


class ProstateTrainDataset(Dataset):
    site = None

    def __init__(self, args):
        self.args = args
        self.cases = read_prostate_split(args.datapath, self.site, 'train')
        self.volumes = []
        self.samples = []
        for case_index, case_root in enumerate(self.cases):
            image = np.load(case_root / 'image.npy', mmap_mode='r')
            mask = np.load(case_root / 'mask.npy', mmap_mode='r')
            if image.shape != mask.shape or image.ndim != 3:
                raise ValueError(f'Invalid prostate volume: {case_root}')
            self.volumes.append((image, mask))
            positive = np.flatnonzero(mask.reshape(-1, mask.shape[2]).any(axis=0))
            self.samples.extend((case_index, int(index)) for index in positive)
        if not self.samples:
            raise ValueError(f'No positive prostate slices for {self.site}')
        site_offset = PROSTATE_SITES.index(self.site) * 10000
        self.transform = A.Compose([
            A.Resize(352, 352),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            ToTensorV2(),
        ], seed=int(args.seed) + site_offset)

    def __getitem__(self, index):
        case_index, slice_index = self.samples[index]
        image, mask = self.volumes[case_index]
        image_slice = adjacent_slices(image, slice_index).astype(np.float32)
        mask_slice = (mask[:, :, slice_index] > 0).astype(np.float32)
        pair = self.transform(image=image_slice, mask=mask_slice)
        return pair['image'], pair['mask']

    def __len__(self):
        return len(self.samples)


class DataProstateBIDMC(ProstateTrainDataset):
    site = 'BIDMC'


class DataProstateBMC(ProstateTrainDataset):
    site = 'BMC'


class DataProstateHK(ProstateTrainDataset):
    site = 'HK'


class DataProstateI2CVB(ProstateTrainDataset):
    site = 'I2CVB'


class DataProstateRUNMC(ProstateTrainDataset):
    site = 'RUNMC'


class DataProstateUCL(ProstateTrainDataset):
    site = 'UCL'
