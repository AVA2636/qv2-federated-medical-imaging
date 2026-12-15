"""Common public polyp evaluation datasets and utilities."""

import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from FedBasicFunc.FedIoU import dice, iou


class _PublicPolypTestDataset(Dataset):
    site = None

    def __init__(self, args):
        self.args = args
        root = args.test_data_path + f'Public_5/test/{self.site}/'
        self.image_root = root + 'images/'
        self.mask_root = root + 'masks/'
        self.samples = os.listdir(self.image_root)
        self.transform = A.Compose([
            A.Resize(352, 352),
            A.Normalize(),
            ToTensorV2(),
        ])

    def __getitem__(self, index):
        name = self.samples[index]
        image = cv2.imread(self.image_root + name)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, _ = image.shape
        mask_path = self.mask_root + name
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) / 255.0
        ground_truth = np.asarray(Image.open(mask_path))
        if ground_truth.ndim == 3:
            ground_truth = ground_truth[:, :, 0]
        pair = self.transform(image=image, mask=mask)
        return (
            pair['image'], pair['mask'], (height, width), name, image,
            ground_truth,
        )

    def __len__(self):
        return len(self.samples)


class FedTestDataCVC(_PublicPolypTestDataset):
    site = 'CVC-300'


class FedTestDataKVA(_PublicPolypTestDataset):
    site = 'Kvasir'
