#!/usr/bin/env python3
"""Training entry point for FedAvg, FlexFair, and the locked qV2 method."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from FedBasicFunc.FedBasic import Train


SITE_COUNTS = {
    'polyp': 2,
    'fundus': 3,
    'cervical': 4,
    'prostate': 6,
    'isic': 4,
}


def build_parser():
    parser = argparse.ArgumentParser(
        description='Public medical-image segmentation with FedAvg, FlexFair, or qV2.'
    )
    parser.add_argument('--datapath', default=os.environ.get('QV2_DATA_ROOT', '../data/'))
    parser.add_argument('--test_data_path', default='')
    parser.add_argument('--savepath', default='../output/')
    parser.add_argument('--run_output_root', default='')
    parser.add_argument('--experiment_id', default='')
    parser.add_argument('--protocol_id', default='')
    parser.add_argument(
        '--public_dataset', choices=tuple(SITE_COUNTS), default='polyp'
    )
    parser.add_argument('--method', choices=('fedavg', 'flexfair', 'qv2'), default='qv2')
    parser.add_argument('--cvc', type=int, choices=(0, 1), default=1)
    parser.add_argument('--kva', type=int, choices=(0, 1), default=1)
    parser.add_argument('--fundus_train_only', type=int, choices=(0, 1), default=0)
    parser.add_argument('--fundus_eval_split', choices=('test', 'val'), default='test')
    parser.add_argument('--polyp_natural_small_protocol', type=int, choices=(0, 1), default=0)
    parser.add_argument('--isic_test_batch_size', type=int, default=1)
    parser.add_argument('--isic_test_workers', type=int, default=0)

    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.4)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', type=int, choices=(0, 1), default=1)
    parser.add_argument('--epoch', type=int, default=30)
    parser.add_argument('--com_round', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--target_GPU', default='0')
    parser.add_argument('--backbone', choices=('res2net50', 'pvt_v2_b2'), default='res2net50')
    parser.add_argument('--snapshot', default=None)
    parser.add_argument('--is_same_initial', type=int, choices=(0, 1), default=1)
    parser.add_argument('--use_color_exchange', type=int, choices=(0, 1), default=1)
    parser.add_argument('--start_test_epoch', type=int, default=100)
    parser.add_argument('--save_model_per_epoch', type=int, default=1)
    parser.add_argument('--start_save_model', type=int, default=100)
    parser.add_argument('--save_global_checkpoints', type=int, choices=(0, 1), default=0)
    parser.add_argument('--save_final_global_checkpoint', type=int, choices=(0, 1), default=0)
    parser.add_argument('--max_steps_per_epoch', type=int, default=0)

    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sample_ratio', type=float, default=1.0)
    parser.add_argument('--sample_seed', type=int, default=None)
    parser.add_argument('--deterministic_training', type=int, choices=(0, 1), default=0)

    parser.add_argument('--penalty_weight', type=float, default=1.0)
    parser.add_argument('--fairness_step', type=int, default=0)
    parser.add_argument(
        '--matched_local_budget', '--fedavg_match_spuv2_budget',
        dest='fedavg_match_spuv2_budget', type=int, choices=(0, 1), default=1,
        help='match local-update budgets across FedAvg, FlexFair, and qV2',
    )
    parser.add_argument('--sequential_fairness_backward', type=int, choices=(0, 1), default=1)
    parser.add_argument('--fairness_amp', type=int, choices=(0, 1), default=0)

    parser.add_argument('--ev1_ea_target', type=float, default=0.01)
    parser.add_argument('--ev1_ea_hysteresis', type=float, default=0.002)
    parser.add_argument('--ev1_warmup', type=int, default=2)
    parser.add_argument('--ev1_worst_weight', type=float, default=1.0)
    parser.add_argument('--ev1_temperature', type=float, default=0.05)
    parser.add_argument('--ev1_secondary_task_ratio', type=float, default=0.25)
    parser.add_argument('--ev1_aggregation_beta', type=float, default=0.25)
    parser.add_argument('--ev1_aggregation_temperature', type=float, default=0.05)
    parser.add_argument('--ev1_max_client_weight', type=float, default=0.5)
    parser.add_argument('--ev1_aggregation_warmup', type=int, default=2)
    parser.add_argument('--ev1_ema_decay', type=float, default=0.8)
    parser.add_argument('--ev1_grad_clip', type=float, default=1.0)
    parser.add_argument('--ev1_eps', type=float, default=1e-8)

    parser.add_argument('--ev11_audit_ema_decay', type=float, default=0.8)
    parser.add_argument('--ev11_confidence_z', type=float, default=1.0)
    parser.add_argument('--ev11_trust_initial', type=float, default=0.5)
    parser.add_argument('--ev11_trust_min', type=float, default=0.1)
    parser.add_argument('--ev11_trust_max', type=float, default=1.0)
    parser.add_argument('--ev11_trust_grow', type=float, default=1.1)
    parser.add_argument('--ev11_trust_shrink', type=float, default=0.5)
    parser.add_argument('--ev11_overall_tolerance', type=float, default=0.01)
    parser.add_argument('--ev11_worst_tolerance', type=float, default=0.01)

    parser.add_argument('--qv1_q', type=float, default=2.0)
    parser.add_argument('--qv1_warmup_rounds', type=int, default=5)
    parser.add_argument('--qv1_improvement_target', type=float, default=0.002)
    parser.add_argument('--qv1_progress_window', type=int, default=3)
    parser.add_argument('--qv1_success_rounds', type=int, default=2)
    parser.add_argument('--qv1_min_weak_control', type=float, default=0.25)
    parser.add_argument('--qv1_max_risk_gain', type=float, default=2.0)
    parser.add_argument('--qv1_min_active_strength', type=float, default=0.15)
    parser.add_argument('--qv1_overall_weight', type=float, default=0.25)
    parser.add_argument('--qv1_worst_weight', type=float, default=0.35)
    parser.add_argument('--qv1_ea_weight', type=float, default=0.40)
    parser.add_argument('--qv1_ea_tolerance', type=float, default=0.01)
    parser.add_argument('--qv1_score_threshold', type=float, default=-1.0)
    parser.add_argument('--qv1_score_patience', type=int, default=2)
    parser.add_argument('--qv1_rollback_streak_limit', type=int, default=3)
    parser.add_argument('--qv1_recovery_rounds', type=int, default=2)

    parser.add_argument('--qv2_gap_gain', type=float, default=1.0)
    parser.add_argument('--qv2_gap_weight', type=float, default=0.35)
    parser.add_argument('--qv2_min_site_factor', type=float, default=0.5)
    return parser


def validate(parser, args):
    positive = {
        '--batch_size': args.batch_size,
        '--epoch': args.epoch,
        '--com_round': args.com_round,
        '--ev1_temperature': args.ev1_temperature,
        '--ev1_aggregation_temperature': args.ev1_aggregation_temperature,
        '--ev1_grad_clip': args.ev1_grad_clip,
        '--ev1_eps': args.ev1_eps,
        '--qv1_improvement_target': args.qv1_improvement_target,
        '--qv1_ea_tolerance': args.qv1_ea_tolerance,
    }
    for option, value in positive.items():
        if value <= 0:
            parser.error(f'{option} must be positive')
    if not 0 < args.sample_ratio <= 1:
        parser.error('--sample_ratio must be in (0, 1]')
    if args.penalty_weight < 0 or args.qv2_gap_gain < 0 or args.qv2_gap_weight < 0:
        parser.error('fairness weights cannot be negative')
    if not 0 < args.qv2_min_site_factor <= 1:
        parser.error('--qv2_min_site_factor must be in (0, 1]')
    if not 0 <= args.ev11_trust_min <= args.ev11_trust_initial <= args.ev11_trust_max <= 1:
        parser.error('EV11 trust values must satisfy 0 <= min <= initial <= max <= 1')
    if args.public_dataset == 'polyp' and not (args.cvc or args.kva):
        parser.error('at least one polyp client must be enabled')


def configure(args):
    args.datapath = str(Path(args.datapath).resolve()) + os.sep
    args.test_data_path = str(
        Path(args.test_data_path or args.datapath).resolve()
    ) + os.sep
    args.sample_seed = args.seed if args.sample_seed is None else args.sample_seed
    args.site_num = SITE_COUNTS[args.public_dataset]
    if args.public_dataset == 'polyp':
        args.site_num = int(bool(args.cvc)) + int(bool(args.kva))
    args.cvc = bool(args.cvc)
    args.kva = bool(args.kva)
    args.nesterov = bool(args.nesterov)
    args.is_same_initial = bool(args.is_same_initial)
    args.alg = args.method
    args.fairness_mode = int(args.method == 'flexfair')
    args.use_weight = 1
    args.fairness_baseline = 'rex'
    if args.fairness_step <= 0:
        args.fairness_step = 8
    if args.method in ('flexfair', 'qv2'):
        args.batch_size = 32
        args.sequential_fairness_backward = 1
    weight = 0.0 if args.method == 'fedavg' else args.penalty_weight
    if args.public_dataset != 'polyp':
        args.use_color_exchange = 0
    if args.run_output_root:
        args.savepath = str(
            Path(args.run_output_root).resolve()
            / args.method
            / f's{args.seed}_w{weight:g}'
        ) + os.sep
    return args


def seed_everything(args):
    if args.deterministic_training:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate(parser, args)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.target_GPU
    configure(args)
    seed_everything(args)
    Train(args).train()


if __name__ == '__main__':
    main()
