#!/usr/bin/env python3
"""Evaluate a pixel-level FedFaiREE adaptation on paired 1% FedAvg models.

FedFaiREE is a binary-classification post-processor. This adaptation treats
pixels as binary examples and the two training sites as sensitive groups.
Its finite-sample guarantee does not carry over because pixels within an
image are dependent.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedBasicFunc.Data.DataCVC import DataCVC
from FedBasicFunc.Data.DataKVA import DataKVA
from FedBasicFunc.Models.FedAvgModel import FedAvgModel


EXPERIMENT_ID = 'fedfairee_pixel_fedavg_1pct_20261113'
SITE_CVC = 'CVC-300'
SITE_KVA = 'Kvasir'


def normalize_logits(logits):
    logits = logits.clone()
    positive = logits > 0
    negative = logits < 0
    if positive.any():
        logits[positive] /= positive.float().mean()
    if negative.any():
        logits[negative] /= negative.float().mean()
    return torch.sigmoid(logits)


def collect_training_scores(model, dataset, site_name, data_root, device):
    image_root = data_root / 'Public_5/train/image' / site_name
    mask_root = data_root / 'Public_5/train/mask' / site_name
    transform = A.Compose([
        A.Normalize(), A.Resize(352, 352), ToTensorV2()
    ])
    positive_scores = []
    negative_scores = []
    model.eval()
    with torch.no_grad():
        for name in dataset.samples:
            image = cv2.cvtColor(
                cv2.imread(str(image_root / name)), cv2.COLOR_BGR2RGB
            )
            mask = cv2.imread(str(mask_root / name), cv2.IMREAD_GRAYSCALE)
            pair = transform(image=image, mask=mask / 255.0)
            tensor = pair['image']
            target = pair['mask']
            logits = model(tensor.unsqueeze(0).to(device).float())
            logits = F.interpolate(
                logits, size=target.shape, mode='bilinear', align_corners=True
            )[0, 0]
            scores = normalize_logits(logits).cpu().numpy().reshape(-1)
            labels = target.numpy().reshape(-1) > 0.5
            positive_scores.append(scores[labels])
            negative_scores.append(scores[~labels])
    return (
        np.sort(np.concatenate(positive_scores)),
        np.sort(np.concatenate(negative_scores)),
    )


def candidate_ranks(count, grid_size):
    size = min(max(2, grid_size), count)
    return np.unique(np.rint(np.linspace(1, count, size)).astype(np.int64))


def beta_samples(ranks, count, offset, draws, generator):
    adjusted = np.clip(ranks + offset, 1, count)
    alpha = adjusted.astype(np.float64)[:, None]
    beta = (count + 1 - adjusted).astype(np.float64)[:, None]
    return generator.beta(alpha, beta, size=(len(ranks), draws))


def select_thresholds(
        groups, fairness_alpha, confidence, draws, grid_size, seed):
    positive = [group[0] for group in groups]
    negative = [group[1] for group in groups]
    ranks = [candidate_ranks(len(scores), grid_size) for scores in positive]
    thresholds = [scores[rank - 1] for scores, rank in zip(positive, ranks)]

    # A rank-grid is the local quantile sketch in this two-client adaptation.
    rank_error = [
        int(np.ceil(len(scores) / max(len(rank), 1)))
        for scores, rank in zip(positive, ranks)
    ]
    generator = np.random.default_rng(seed)
    lower = [
        beta_samples(rank, len(scores), -error, draws, generator)
        for rank, scores, error in zip(ranks, positive, rank_error)
    ]
    upper = [
        beta_samples(rank, len(scores), error + 1, draws, generator)
        for rank, scores, error in zip(ranks, positive, rank_error)
    ]

    violation = np.empty((len(ranks[0]), len(ranks[1])), dtype=np.float64)
    for index in range(len(ranks[0])):
        first_tail = (
            upper[0][index][None, :] - lower[1] > fairness_alpha
        ).mean(axis=1)
        second_tail = (
            upper[1] - lower[0][index][None, :] > fairness_alpha
        ).mean(axis=1)
        violation[index] = first_tail + second_tail

    errors = []
    for group_index in range(2):
        pos = positive[group_index]
        neg = negative[group_index]
        group_errors = []
        for threshold in thresholds[group_index]:
            false_negative = np.searchsorted(pos, threshold, side='right')
            false_positive = len(neg) - np.searchsorted(
                neg, threshold, side='right'
            )
            group_errors.append(false_negative + false_positive)
        errors.append(np.asarray(group_errors, dtype=np.float64))

    feasible = violation < (1.0 - confidence)
    if not feasible.any():
        best = np.unravel_index(np.argmin(violation), violation.shape)
        selection = 'minimum_violation_fallback'
    else:
        objective = errors[0][:, None] + errors[1][None, :]
        objective[~feasible] = np.inf
        best = np.unravel_index(np.argmin(objective), objective.shape)
        selection = 'fedfairee_feasible'

    selected = [float(thresholds[0][best[0]]), float(thresholds[1][best[1]])]
    tprs = [
        float((scores > threshold).mean())
        for scores, threshold in zip(positive, selected)
    ]
    return {
        'thresholds': selected,
        'positive_counts': [len(value) for value in positive],
        'negative_counts': [len(value) for value in negative],
        'candidate_counts': [len(value) for value in ranks],
        'rank_errors': rank_error,
        'selection': selection,
        'violation_probability_bound': float(violation[best]),
        'training_tpr': tprs,
        'training_deoo': abs(tprs[0] - tprs[1]),
    }


def test_site_map(data_root):
    mapping = {}
    path = data_root / 'Public_5/test/test_mean.csv'
    with path.open(newline='', encoding='utf-8') as handle:
        for row in csv.reader(handle):
            if row:
                mapping[Path(row[1]).stem] = row[0]
    return mapping


def evaluate(model, data_root, thresholds, device):
    images = data_root / 'Public_5/test/CVC_KVA/images'
    masks = data_root / 'Public_5/test/CVC_KVA/masks'
    mapping = test_site_map(data_root)
    per_site = {SITE_CVC: [], SITE_KVA: []}
    all_dice = []
    threshold_use = {'cvc': 0, 'kva': 0, 'default': 0}
    model.eval()
    with torch.no_grad():
        for image_path in sorted(images.iterdir()):
            image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
            mask = cv2.imread(str(masks / image_path.name), cv2.IMREAD_GRAYSCALE)
            tensor = A.Compose([A.Normalize(), ToTensorV2()])(
                image=image
            )['image'].unsqueeze(0).to(device).float()
            logits = model(tensor)
            logits = F.interpolate(
                logits, size=mask.shape, mode='bilinear', align_corners=True
            )[0, 0]
            scores = normalize_logits(logits).cpu().numpy()
            site = mapping.get(image_path.stem)
            if site == SITE_CVC:
                threshold = thresholds[0]
                threshold_use['cvc'] += 1
            elif site == SITE_KVA:
                threshold = thresholds[1]
                threshold_use['kva'] += 1
            else:
                threshold = 0.5
                threshold_use['default'] += 1
            prediction = scores > threshold
            target = mask > 127
            intersection = np.logical_and(prediction, target).sum()
            dice = float(
                2.0 * intersection
                / max(int(prediction.sum() + target.sum()), 1)
            )
            all_dice.append(dice)
            if site in per_site:
                per_site[site].append(dice)

    mean_dice = float(np.mean(all_dice))
    cvc_dice = float(np.mean(per_site[SITE_CVC]))
    kva_dice = float(np.mean(per_site[SITE_KVA]))
    return {
        'mean_dice': mean_dice,
        'cvc_dice': cvc_dice,
        'kva_dice': kva_dice,
        'worst_site_dice': min(cvc_dice, kva_dice),
        'ea': max(abs(cvc_dice - mean_dice), abs(kva_dice - mean_dice)),
        'test_image_counts': threshold_use,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--sample-seed', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fairness-alpha', type=float, default=0.10)
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--monte-carlo-draws', type=int, default=1000)
    parser.add_argument('--grid-size', type=int, default=129)
    args = parser.parse_args()
    if not 0 < args.fairness_alpha < 1:
        parser.error('--fairness-alpha must be in (0, 1)')
    if not 0 < args.confidence < 1:
        parser.error('--confidence must be in (0, 1)')

    data_root = Path(args.data_root).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    device = torch.device(args.device)
    data_args = SimpleNamespace(
        datapath=str(data_root) + '/', sample_ratio=0.01,
        sample_seed=args.sample_seed, use_color_exchange=0,
        backbone='res2net50', snapshot=str(checkpoint),
    )
    model = FedAvgModel(data_args).to(device)
    datasets = [DataCVC(data_args), DataKVA(data_args)]
    groups = [
        collect_training_scores(model, datasets[0], 'site_CVC', data_root, device),
        collect_training_scores(model, datasets[1], 'site_KVA', data_root, device),
    ]
    selection = select_thresholds(
        groups, args.fairness_alpha, args.confidence,
        args.monte_carlo_draws, args.grid_size,
        seed=1729 + args.sample_seed,
    )
    metrics = evaluate(model, data_root, selection['thresholds'], device)
    result = {
        'experiment_id': EXPERIMENT_ID,
        'method': 'fedavg_plus_fedfairee_pixel_adaptation',
        'theory_guarantee_retained': False,
        'theory_note': 'pixels within each image are statistically dependent',
        'checkpoint': str(checkpoint),
        'sample_ratio': 0.01,
        'sample_seed': args.sample_seed,
        'fairness_alpha': args.fairness_alpha,
        'confidence': args.confidence,
        'monte_carlo_draws': args.monte_carlo_draws,
        'grid_size': args.grid_size,
        **selection,
        **metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
