#!/usr/bin/env python3
"""Compute a v2-compatible fixed floor from a FedAvg global checkpoint."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedBasicFunc.Data.DataCVC import DataCVC
from FedBasicFunc.Data.DataKVA import DataKVA
from FedBasicFunc.Models.FedAvgModel import FedAvgModel
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--datapath', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--sample-ratio', type=float, default=0.01)
    parser.add_argument('--sample-seed', type=int, required=True)
    parser.add_argument('--backbone', default='res2net50')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--use-color-exchange', type=int, default=1)
    parser.add_argument('--audit-seed', type=int, default=1729)
    parser.add_argument('--audit-batch-size', type=int, default=8)
    parser.add_argument('--audit-repeats', type=int, default=2)
    parser.add_argument('--audit-confidence', type=float, default=0.90)
    parser.add_argument('--audit-bootstrap-samples', type=int, default=2000)
    parser.add_argument('--floor-temperature', type=float, default=0.1)
    args = parser.parse_args()

    if not 0 < args.sample_ratio <= 1:
        parser.error('--sample-ratio must be in (0, 1]')
    if not 0 < args.audit_confidence < 1:
        parser.error('--audit-confidence must be in (0, 1)')

    checkpoint = str(Path(args.checkpoint).resolve())
    data_args = SimpleNamespace(
        datapath=args.datapath.rstrip('/\\') + '/',
        sample_ratio=args.sample_ratio,
        sample_seed=args.sample_seed,
        use_color_exchange=args.use_color_exchange,
        backbone=args.backbone,
        snapshot=checkpoint,
    )
    device = torch.device(args.device)
    model = FedAvgModel(data_args).to(device)

    audit = SPUFlexFairV2TrainPublic.__new__(SPUFlexFairV2TrainPublic)
    audit.global_model = model
    audit.loader_list = [
        SimpleNamespace(dataset=DataCVC(data_args)),
        SimpleNamespace(dataset=DataKVA(data_args)),
    ]
    audit.spu_eps = 1e-8
    audit.spuv2_audit_seed = args.audit_seed
    audit.spuv2_audit_batch_size = args.audit_batch_size
    audit.spuv2_audit_repeats = args.audit_repeats
    audit.spuv2_audit_confidence = args.audit_confidence
    audit.spuv2_audit_bootstrap_samples = args.audit_bootstrap_samples
    audit.spuv2_floor_temperature = args.floor_temperature

    site_stats = audit._audit_global_soft_dice()
    site_lcbs = torch.tensor(
        [item['lcb'] for item in site_stats], dtype=torch.float64
    )
    fixed_floor = float(audit._softmin(site_lcbs))
    result = {
        'checkpoint': checkpoint,
        'sample_ratio': args.sample_ratio,
        'sample_seed': args.sample_seed,
        'backbone': args.backbone,
        'use_color_exchange': args.use_color_exchange,
        'audit_seed': args.audit_seed,
        'audit_batch_size': args.audit_batch_size,
        'audit_repeats': args.audit_repeats,
        'audit_confidence': args.audit_confidence,
        'audit_bootstrap_samples': args.audit_bootstrap_samples,
        'floor_temperature': args.floor_temperature,
        'site_stats': site_stats,
        'spuv2_fixed_floor': fixed_floor,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
