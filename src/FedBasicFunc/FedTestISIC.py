import csv
import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from FedBasicFunc.Data.DataFundus import read_image
from FedBasicFunc.Data.DataISIC import ISIC_SITES, read_isic_split


class ISICTestDataset(Dataset):
    def __init__(self, args, site):
        self.samples = read_isic_split(args.test_data_path, site, 'test')
        self.transform = A.Compose([
            A.Resize(352, 352), A.Normalize(), ToTensorV2()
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
        height, width = mask.shape
        pair = self.transform(image=image)
        return pair['image'], (mask > 0).astype(np.uint8), (height, width), image_path.name

    def __len__(self):
        return len(self.samples)


def _collate_isic_test(batch):
    images, masks, shapes, names = zip(*batch)
    return torch.stack(images), masks, shapes, names


def _site_scores(model, args, site, writer):
    loader = DataLoader(
        ISICTestDataset(args, site),
        batch_size=args.isic_test_batch_size,
        shuffle=False,
        num_workers=args.isic_test_workers,
        pin_memory=True,
        collate_fn=_collate_isic_test,
    )
    scores = []
    with torch.no_grad():
        for images, masks, shapes, names in loader:
            logits = model(images.cuda().float())
            for index, (mask, shape, name) in enumerate(
                    zip(masks, shapes, names)):
                height, width = shape
                prediction_logits = F.interpolate(
                    logits[index:index + 1],
                    size=(height, width),
                    mode='bilinear',
                    align_corners=True,
                )[0, 0]
                prediction = (
                    torch.sigmoid(prediction_logits) >= 0.5
                ).cpu().numpy()
                target = mask.astype(bool)
                intersection = np.logical_and(
                    prediction, target
                ).sum(dtype=np.float64)
                denominator = (
                    prediction.sum(dtype=np.float64)
                    + target.sum(dtype=np.float64)
                )
                score = float(
                    (2.0 * intersection + 1.0) / (denominator + 1.0)
                )
                scores.append(score)
                writer.writerow([site, name, score])
    return scores


def RunFedTestISIC(training_model, args, cur_model_path, cur_epoch):
    os.makedirs(cur_model_path, exist_ok=True)
    output_path = os.path.join(cur_model_path, f'epoch_{cur_epoch + 1}_PREC.csv')
    was_training = training_model.training
    training_model.eval()
    all_scores, site_dice = [], []
    with open(output_path, 'w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['site', 'image', 'dice'])
        for site in ISIC_SITES:
            scores = _site_scores(training_model, args, site, writer)
            all_scores.extend(scores)
            site_dice.append(float(np.mean(scores)))
    training_model.train(was_training)
    return [float(np.mean(all_scores)), *site_dice], []
