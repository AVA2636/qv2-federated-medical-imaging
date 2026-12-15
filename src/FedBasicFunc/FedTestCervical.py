import csv
import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from FedBasicFunc.Data.DataCervical import CERVICAL_SITES, read_cervical_split
from FedBasicFunc.Data.DataFundus import read_image


class CervicalTestDataset(Dataset):
    def __init__(self, args, site):
        self.samples = read_cervical_split(args.test_data_path, site, 'test')
        self.transform = A.Compose([
            A.Resize(352, 352), A.Normalize(), ToTensorV2()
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
        height, width = label.shape
        pair = self.transform(image=image)
        return (
            pair['image'], (label > 0).astype(np.uint8),
            (height, width), image_path.name,
        )

    def __len__(self):
        return len(self.samples)


def _site_scores(model, args, site, writer):
    loader = DataLoader(
        CervicalTestDataset(args, site), batch_size=1, shuffle=False,
        num_workers=0, pin_memory=True,
    )
    scores = []
    with torch.no_grad():
        for image, label, shape, name in loader:
            image = image.cuda().float()
            logits = model(image)
            height, width = int(shape[0]), int(shape[1])
            logits = F.interpolate(
                logits, size=(height, width), mode='bilinear',
                align_corners=True,
            )[0, 0]
            prediction = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
            target = label[0].numpy().astype(bool)
            intersection = np.logical_and(
                prediction, target
            ).sum(dtype=np.float64)
            denominator = (
                prediction.sum(dtype=np.float64)
                + target.sum(dtype=np.float64)
            )
            score = float((2.0 * intersection + 1.0) / (denominator + 1.0))
            scores.append(score)
            writer.writerow([site, name[0], score])
    return scores


def RunFedTestCervical(training_model, args, cur_model_path, cur_epoch):
    os.makedirs(cur_model_path, exist_ok=True)
    output_path = os.path.join(cur_model_path, f'epoch_{cur_epoch + 1}_PREC.csv')
    was_training = training_model.training
    training_model.eval()
    all_scores = []
    site_dice = []
    with open(output_path, 'w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['site', 'image', 'dice'])
        for site in CERVICAL_SITES:
            scores = _site_scores(training_model, args, site, writer)
            all_scores.extend(scores)
            site_dice.append(float(np.mean(scores)))
    training_model.train(was_training)
    overall = float(np.mean(all_scores))
    return [overall, *site_dice], []
