import csv
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from FedBasicFunc.Data.DataProstate import (
    PROSTATE_SITES, adjacent_slices, read_prostate_split,
)


def _case_dice(model, case_root, batch_size=8):
    image = np.load(case_root / 'image.npy', mmap_mode='r')
    mask = np.load(case_root / 'mask.npy', mmap_mode='r')
    positive = np.flatnonzero(mask.reshape(-1, mask.shape[2]).any(axis=0))
    if not len(positive):
        raise ValueError(f'No prostate label in {case_root}')
    first, last = max(0, int(positive.min()) - 1), min(
        mask.shape[2] - 1, int(positive.max()) + 1
    )
    intersection = 0.0
    denominator = 0.0
    for start in range(first, last + 1, batch_size):
        indices = list(range(start, min(last + 1, start + batch_size)))
        slices = []
        for index in indices:
            item = adjacent_slices(image, index).astype(np.float32)
            item = cv2.resize(item, (352, 352), interpolation=cv2.INTER_LINEAR)
            slices.append(np.moveaxis(item, -1, 0))
        tensor = torch.from_numpy(np.stack(slices)).cuda().float()
        logits = model(tensor)
        logits = F.interpolate(
            logits, size=mask.shape[:2], mode='bilinear', align_corners=True
        )[:, 0]
        predictions = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
        targets = np.stack([(mask[:, :, index] > 0) for index in indices])
        intersection += np.logical_and(predictions, targets).sum(dtype=np.float64)
        denominator += predictions.sum(dtype=np.float64)
        denominator += targets.sum(dtype=np.float64)
    return float((2.0 * intersection + 1.0) / (denominator + 1.0))


def _site_dice(model, args, site, writer):
    scores = []
    for case_root in read_prostate_split(args.test_data_path, site, 'test'):
        score = _case_dice(model, case_root)
        scores.append(score)
        writer.writerow([site, case_root.name, score])
    return float(np.mean(scores))


def RunFedTestProstate(training_model, args, cur_model_path, cur_epoch):
    os.makedirs(cur_model_path, exist_ok=True)
    output_path = os.path.join(cur_model_path, f'epoch_{cur_epoch + 1}_PREC.csv')
    was_training = training_model.training
    training_model.eval()
    with torch.no_grad(), open(
            output_path, 'w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['site', 'case', 'volume_dice'])
        site_scores = [
            _site_dice(training_model, args, site, writer)
            for site in PROSTATE_SITES
        ]
    training_model.train(was_training)
    macro_dice = float(np.mean(site_scores))
    max_gap = float(max(site_scores) - min(site_scores))
    return [macro_dice, *site_scores, max_gap], []
