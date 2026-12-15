from FedBasicFunc.FedBasic import *
from pathlib import Path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # fill in your path
    home_root = '/home/zmh/FlexFair-reproduction/data/'
    save_root = '../public/output'

    parser.add_argument('--datapath', type=str, default=home_root)
    parser.add_argument('--test_data_path', type=str, default=home_root)
    parser.add_argument('--savepath', type=str, default=save_root)
    parser.add_argument('--run_output_root', type=str, default='',
                        help='isolated root for a named experiment')
    parser.add_argument('--fundus_train_only', type=int, choices=(0, 1), default=0)
    parser.add_argument('--fundus_eval_split', choices=('test', 'val'), default='test')
    parser.add_argument('--isic_test_batch_size', type=int, default=1)
    parser.add_argument('--isic_test_workers', type=int, default=0)
    parser.add_argument('--polyp_natural_small_protocol', type=int,
                        choices=(0, 1), default=0,
                        help='run on a pre-built full small-polyp split')
    
    parser.add_argument('--use_private_dataset', type=int, default=0)
    parser.add_argument('--shengfuyou', type=bool, default=False)
    parser.add_argument('--newzhongda', type=bool, default=False)
    parser.add_argument('--newzhongzhong', type=bool, default=False)
    parser.add_argument('--newzhongyi', type=bool, default=False)

    parser.add_argument('--use_public_dataset', type=int, default=1)
    parser.add_argument(
        '--public_dataset', choices=('polyp', 'fundus', 'cervical', 'prostate', 'isic'),
        default='polyp',
    )
    parser.add_argument('--cvc', type=bool, default=True)
    parser.add_argument('--kva', type=bool, default=True)
    
    parser.add_argument('--mode', default='train')
    parser.add_argument('--experiment_id', type=str, default='',
                        help='optional run identifier recorded in args.txt')
    parser.add_argument('--protocol_id', type=str, default='',
                        help='locked experiment protocol identifier')
    
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', default=True)
    
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--deterministic_training', type=int, choices=(0, 1),
                        default=0,
                        help='Enable deterministic PyTorch/CUDA execution for protocol runs')
    parser.add_argument('--snapshot', default=None)
    # site count involved in training, no need to change
    parser.add_argument('--site_num', type=int, default=0,
                        help='how many sites (different datasets) are involved)')
    parser.add_argument('--is_same_initial', type=bool, default=True,
                        help='Whether initial all the models with the same parameters in fedavg')

    
    parser.add_argument('--lr', type=float, default=0.4)
    parser.add_argument('--epoch', type=int, default=30)
    parser.add_argument('--com_round', type=int, default=1, help='number of maximum communication round')
    # Color exchange (SANet) for Polyp
    parser.add_argument('--use_color_exchange', type=int, default=1, help='Use CE module in SANet')
    
    # algorithm use
    parser.add_argument('--alg', type=str, default='fedavg',
                        help='fl algorithms: fedavg/fedprox/scaffold/fednova')
    parser.add_argument('--target_GPU', type=str, default='0', help='Choose which GPU to use')

    
    # FredProx para 
    parser.add_argument('--miu', type=float, default=0.001, help='Miu for FedProx')
    # FedNova para 
    parser.add_argument('--rho', type=float, default=0, help='Parameter controlling the momentum SGD, as well as FedNova')
    # Scaffold para 
    parser.add_argument('--c_lr', default=0.9)
    # FairFed para 
    parser.add_argument('--beta', type=float, default=0.9)


    # CPU/GPU
    parser.add_argument('--device', type=str, default='cuda:0', help='Select which device to run')
    parser.add_argument('--save_model_per_epoch', type=int, default=1, help='How many epochs to save model once')
    parser.add_argument('--start_save_model', type=int, default=100, help='Which epoch to start saving model')
    parser.add_argument('--save_global_checkpoints', type=int, default=0,
                        help='Save large per-round global checkpoints; metrics are always saved')
    parser.add_argument('--save_final_global_checkpoint', type=int, default=0,
                        help='Save only the final aggregated global checkpoint')
    parser.add_argument('--backbone', type=str, default='res2net50', help='res2net50 / pvt_v2_b2')
    parser.add_argument('--start_test_epoch', type=int, default=100, help='Which epoch to start test.py')
    parser.add_argument('--csv_path', type=str, default='', help='where to save csv')
    
    parser.add_argument('--seed', type = int, default=0)
    parser.add_argument('--sample_ratio', type=float, default=1.0,
                        help='Fraction of each client training set to retain; test sets stay complete')
    parser.add_argument('--sample_seed', type=int, default=None,
                        help='Seed for deterministic client-local subsampling; defaults to --seed')
    
    

    # penalty weight on FlexFair
    parser.add_argument('--penalty_weight', type=float, default=1.0)
    parser.add_argument('--fairness_loss_mode', default='ce_loss', help='ce_loss / dice_loss / total_loss')
    parser.add_argument('--ft_epoch', default=1)
    parser.add_argument('--ft_lr', default=1e-5)
    parser.add_argument('--ft_is_std', default=1)

    parser.add_argument('--only_correspond_testset', default=1)
    parser.add_argument('--temp_input', default=None)
    parser.add_argument('--ood_use_fed', default=0)
    parser.add_argument('--fairness_mode', default=0, help='Choose Fairness model')
    parser.add_argument('--fairness_epoch', default=75)
    parser.add_argument('--fairness_target', default='site', help='site / rgb / Scale / Lightness')
    parser.add_argument('--use_weight', default=1)
    parser.add_argument('--fairness_step', type=int, default=0)
    parser.add_argument('--fedavg_match_spuv2_budget', type=int, default=1,
                        help='match FedAvg batch size and local steps to SPU-FlexFair')
    parser.add_argument('--max_steps_per_epoch', type=int, default=0,
                        help='Limit batches per epoch for smoke tests; 0 runs the full epoch')
    parser.add_argument('--sequential_fairness_backward', type=int, default=0,
                        help='Use an exact two-pass fairness gradient to reduce GPU memory')
    parser.add_argument('--fairness_amp', type=int, default=0,
                        help='Use CUDA mixed precision for memory-constrained FlexFair training')
    parser.add_argument('--use_private_color_exchange', default=0)

    
    parser.add_argument('--method', default='fairmixup')

    # C-SAGE-FL: client-performance fairness for uneven sample sizes
    parser.add_argument('--csage_kappa', type=float, default=5.0,
                        help='pseudo-count used to shrink small-client risk estimates')
    parser.add_argument('--csage_gamma', type=float, default=0.5,
                        help='sublinear sample-size exponent in client weights')
    parser.add_argument('--csage_beta', type=float, default=0.2,
                        help='fairness compensation strength')
    parser.add_argument('--csage_z_clip', type=float, default=2.0,
                        help='clip value for uncertainty-normalized deficits')
    parser.add_argument('--csage_eps', type=float, default=1e-8)
    parser.add_argument('--csage_update_shrink', type=int, default=0,
                        help='shrink small-client updates toward a trimmed reference')
    parser.add_argument('--csage_use_dice', type=int, default=1,
                        help='use local Dice deficit instead of CE+dice training loss')
    parser.add_argument('--csage_ema_decay', type=float, default=0.9,
                        help='EMA decay for the client Dice deficit')
    parser.add_argument('--csage_freeze_bn', type=int, default=1,
                        help='freeze BatchNorm running statistics for small-sample training')
    parser.add_argument('--csage_adaptive_epochs', type=int, default=1,
                        help='use a smaller local epoch budget at tiny sample ratios')
    parser.add_argument('--csage_lr', type=float, default=0.04,
                        help='stable base learning rate for C-SAGE v2')
    parser.add_argument('--csage_grad_clip', type=float, default=1.0,
                        help='maximum gradient norm for C-SAGE v2')
    parser.add_argument('--csage_warmup_rounds', type=int, default=5,
                        help='use FedAvg weights during initial communication rounds')
    parser.add_argument('--csage_min_weight', type=float, default=0.3,
                        help='minimum raw client aggregation weight after warm-up')
    parser.add_argument('--csage_max_weight', type=float, default=0.7,
                        help='maximum raw client aggregation weight after warm-up')
    parser.add_argument('--csage_fedbn', type=int, default=1,
                        help='keep BatchNorm running statistics local to each client')

    # SPU-FlexFair: small-sample-prioritized uncertainty-aware FlexFair
    parser.add_argument('--spu_tau', type=float, default=10.0,
                        help='pseudo-count for shrinking noisy site risks')
    parser.add_argument('--spu_ucb_z', type=float, default=0.5,
                        help='uncertainty multiplier for upper-confidence site risk')
    parser.add_argument('--spu_rho', type=float, default=0.1,
                        help='weight of the smooth worst-site risk term')
    parser.add_argument('--spu_temperature', type=float, default=0.2,
                        help='temperature of the smooth maximum risk')
    parser.add_argument('--spu_ema_decay', type=float, default=0.9)
    parser.add_argument('--spu_lambda_kappa', type=float, default=20.0,
                        help='effective sample size at half fairness strength')
    parser.add_argument('--spu_lambda_warmup', type=int, default=6,
                        help='round scale for gradually enabling fairness')
    parser.add_argument('--spu_a_small', type=float, default=0.85,
                        help='minimum task-gradient share at very small sample sizes')
    parser.add_argument('--spu_a_large', type=float, default=0.55,
                        help='minimum task-gradient share at large sample sizes')
    parser.add_argument('--spu_a_kappa', type=float, default=40.0)
    parser.add_argument('--spu_sample_power', type=float, default=0.5,
                        help='sublinear client sample-size exponent')
    parser.add_argument('--spu_aggregation_beta', type=float, default=0.3,
                        help='risk compensation in server aggregation')
    parser.add_argument('--spu_score_clip', type=float, default=2.0)
    parser.add_argument('--spu_max_weight_factor', type=float, default=3.0,
                        help='maximum weight relative to FedAvg')
    parser.add_argument('--spu_aggregation_warmup', type=int, default=3)
    parser.add_argument('--spu_grad_clip', type=float, default=1.0)
    parser.add_argument('--spu_eps', type=float, default=1e-8)
    parser.add_argument('--spuv2_floor_weight', type=float, default=1.0,
                        help='strength of the differentiable worst-site Dice floor')
    parser.add_argument('--spuv2_floor_tolerance', type=float, default=0.02,
                        help='allowed audited-LCB regression below the frozen floor')
    parser.add_argument('--spuv2_floor_warmup', type=int, default=10,
                        help='audit rounds before freezing the adaptive self-baseline')
    parser.add_argument('--spuv2_floor_window', type=int, default=3,
                        help='final calibration audits used for the frozen median')
    parser.add_argument('--spuv2_fixed_floor', type=float, default=-1.0,
                        help='pre-registered audited soft-min Dice LCB; negative uses a self-baseline')
    parser.add_argument('--spuv2_floor_temperature', type=float, default=0.1,
                        help='temperature for the differentiable worst-site Dice estimate')
    parser.add_argument('--spuv2_dual_lr', type=float, default=5.0,
                        help='dual ascent rate for global worst-site floor violations')
    parser.add_argument('--spuv2_dual_max', type=float, default=20.0,
                        help='maximum global floor dual multiplier')
    parser.add_argument('--spuv2_audit_seed', type=int, default=1729,
                        help='fixed RNG seed for comparable round-level audits')
    parser.add_argument('--spuv2_audit_batch_size', type=int, default=8,
                        help='batch size for full local-training-set global audits')
    parser.add_argument('--spuv2_audit_repeats', type=int, default=2,
                        help='fixed augmentation evaluations averaged per training image')
    parser.add_argument('--spuv2_audit_confidence', type=float, default=0.90,
                        help='one-sided bootstrap confidence level for site Dice LCBs')
    parser.add_argument('--spuv2_audit_bootstrap_samples', type=int, default=2000,
                        help='bootstrap resamples used by each site audit')
    parser.add_argument('--spuv21_gap_target', type=float, default=0.05,
                        help='audited client Dice-gap target')
    parser.add_argument('--spuv21_gap_hysteresis', type=float, default=0.01)
    parser.add_argument('--spuv21_audit_ema_decay', type=float, default=0.8)
    parser.add_argument('--spuv21_secondary_task_ratio', type=float, default=0.6,
                        help='secondary task share on the audited weak client')
    parser.add_argument('--spuv21_strong_task_ratio', type=float, default=0.5,
                        help='task share retained by stronger clients')
    parser.add_argument('--spuv21_min_evidence', type=float, default=0.2,
                        help='minimum gap-to-uncertainty ratio for activation')
    parser.add_argument('--spuv21_performance_tolerance', type=float, default=0.02,
                        help='allowed audited overall-Dice decrease before task recovery')
    parser.add_argument('--spuv21_performance_warmup', type=int, default=3,
                        help='audits used to calibrate the overall-Dice soft floor')
    parser.add_argument('--spuv22_confirm_rounds', type=int, default=2,
                        help='consecutive reliable weak-site audits required for activation')
    parser.add_argument('--spuv22_release_rounds', type=int, default=2,
                        help='consecutive resolved audits required for deactivation')
    parser.add_argument('--spuv22_weak_probability', type=float, default=0.7,
                        help='minimum bootstrap probability for a reliable weak site')
    parser.add_argument('--spuv22_trust_min', type=float, default=0.1,
                        help='minimum fairness trust-region radius')
    parser.add_argument('--spuv22_trust_max', type=float, default=0.5,
                        help='maximum fairness trust-region radius')
    parser.add_argument('--spuv22_trust_grow', type=float, default=1.25)
    parser.add_argument('--spuv22_trust_shrink', type=float, default=0.5)
    parser.add_argument('--spuv22_decline_rounds', type=int, default=2,
                        help='joint weak-site and overall declines before shrinking trust')
    parser.add_argument('--spuv22_decline_tolerance', type=float, default=0.01)
    parser.add_argument('--spuv23_confirm_rounds', type=int, default=3)
    parser.add_argument('--spuv23_release_rounds', type=int, default=2)
    parser.add_argument('--spuv23_weak_probability', type=float, default=0.9)
    parser.add_argument('--spuv23_audit_folds', type=int, default=3)
    parser.add_argument('--spuv23_fold_agreement', type=float, default=2.0 / 3.0)
    parser.add_argument('--spuv23_trust_min', type=float, default=0.05)
    parser.add_argument('--spuv23_trust_max', type=float, default=0.2)
    parser.add_argument('--spuv23_trust_grow', type=float, default=1.25)
    parser.add_argument('--spuv23_trust_shrink', type=float, default=0.5)
    parser.add_argument('--spuv23_accept_ratio', type=float, default=0.25)
    parser.add_argument('--spuv23_grow_ratio', type=float, default=0.75)
    parser.add_argument('--spuv23_performance_tolerance', type=float, default=0.01)
    parser.add_argument('--spuv23_budget_low', type=float, default=0.05)
    parser.add_argument('--spuv23_budget_mid', type=float, default=0.1)
    parser.add_argument('--spuv23_budget_high', type=float, default=0.2)
    parser.add_argument('--spuv24_weak_probability', type=float, default=0.7)
    parser.add_argument('--spuv24_weak_confirm_rounds', type=int, default=2)
    parser.add_argument('--spuv24_min_gap', type=float, default=0.005)
    parser.add_argument('--spuv24_gap_scale', type=float, default=0.02)
    parser.add_argument('--spuv24_high_probability', type=float, default=0.7)
    parser.add_argument('--spuv24_high_confirm_rounds', type=int, default=2)
    parser.add_argument('--spuv24_high_restraint_ratio', type=float, default=0.5)
    parser.add_argument('--spuv24_overall_tolerance', type=float, default=0.01)
    parser.add_argument('--spuv24_worst_tolerance', type=float, default=0.01)
    parser.add_argument('--spuv24_rollback_on_violation', type=int, default=1)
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
    parser.add_argument('--ev12_weak_power', type=float, default=2.0)
    parser.add_argument('--ev12_max_strong_restraint', type=float, default=0.5)
    parser.add_argument('--ev12_ea_scale', type=float, default=0.05)
    parser.add_argument('--ev12_ea_acceptance_slack', type=float, default=0.005)
    parser.add_argument('--ev12_warmup_rounds', type=int, default=5)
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
    parser.add_argument('--qv2s_gap_ema_decay', type=float, default=0.8)
    parser.add_argument('--qv2r_gap_ema_decay', type=float, default=0.7)
    parser.add_argument('--qv2r_gap_step_limit', type=float, default=0.25)
    parser.add_argument('--qv2r_gap_confirm_rounds', type=int, default=2)
    parser.add_argument('--qv2r_uncertainty_ratio', type=float, default=1.0)
    parser.add_argument('--qv2r2_gap_ema_decay', type=float, default=0.5)
    parser.add_argument('--qv2r2_gap_step_limit', type=float, default=0.25)
    parser.add_argument('--qv2r2_gap_confirm_rounds', type=int, default=2)
    parser.add_argument('--qv2r2_uncertainty_ratio', type=float, default=1.0)
    parser.add_argument('--qv2r2_weight_ema_decay', type=float, default=0.5)
    parser.add_argument('--qv2r2_weight_step_limit', type=float, default=0.08)
    parser.add_argument('--qv3_weight_scale', type=float, default=1.0)
    parser.add_argument('--qv3_max_fairness_share', type=float, default=1.0)
    parser.add_argument('--qv3_client_cap_multiplier', type=float, default=2.0)
    parser.add_argument('--qv3_min_ea_target', type=float, default=0.005)
    parser.add_argument('--qv3_uncertainty_scale', type=float, default=1.0)
    parser.add_argument('--qv3_case_batch_size', type=int, default=8)
    parser.add_argument('--qv3_range_mix', type=float, default=0.5)
    parser.add_argument('--qv4_consistent_range_mix', type=float, default=0.5)
    parser.add_argument('--qv4_conflict_range_mix', type=float, default=0.9)
    parser.add_argument('--qv4_mix_ema_decay', type=float, default=0.8)
    parser.add_argument('--av1_case_batch_size', type=int, default=8)
    parser.add_argument('--av1_client_cap_multiplier', type=float, default=2.0)
    parser.add_argument(
        '--av1_audit_split', choices=('auto', 'train', 'val'), default='auto',
    )
    parser.add_argument(
        '--qv3_audit_split', choices=('auto', 'train', 'val'), default='auto',
    )
    parser.add_argument('--ev2_afl_eta', type=float, default=2.0,
                        help='AFL exponentiated-gradient step size')
    parser.add_argument('--afl_eta', type=float, default=2.0,
                        help='standalone AFL exponentiated-gradient step size')
    parser.add_argument('--qffl_q', type=float, default=2.0)
    parser.add_argument('--fedmgda_min_weight', type=float, default=0.1)
    parser.add_argument('--fcfl_beta', type=float, default=3.0)
    parser.add_argument('--fedheal_alignment_floor', type=float, default=0.05)
    parser.add_argument('--fedce_offset', type=float, default=0.5)
    parser.add_argument('--ev2_afl_blend', type=float, default=0.35,
                        help='maximum AFL share in EV2 server weights')
    parser.add_argument('--ev2_afl_relax', type=float, default=0.25,
                        help='mixture relaxation toward FedAvg when inactive')
    parser.add_argument('--ev2_min_weight_ratio', type=float, default=0.5,
                        help='minimum client weight relative to FedAvg')
    parser.add_argument('--ev3_cka_strength', type=float, default=0.5,
                        help='maximum Fed-LWR correction around EV2 weights')
    parser.add_argument('--ev3_cka_ema_decay', type=float, default=0.8)
    parser.add_argument('--ev3_cka_kappa', type=float, default=20.0,
                        help='effective sample size at half CKA reliability')
    parser.add_argument('--ev3_cka_warmup', type=int, default=3)
    parser.add_argument('--ev3_cka_max_factor', type=float, default=1.25,
                        help='per-layer multiplicative trust bound')
    parser.add_argument('--ev3_weak_floor_ratio', type=float, default=1.0,
                        help='weak-site layer floor relative to EV2 weight')
    parser.add_argument('--ev21_fairness_ratio', type=float, default=0.7,
                        help='explicit fairness direction share in EV2-1')
    parser.add_argument('--ev21_audit_ema_decay', type=float, default=0.8)
    parser.add_argument('--ev21_mixture_decay', type=float, default=0.2,
                        help='per-round decay of stale AFL state toward FedAvg')
    parser.add_argument('--ev21_confidence_z', type=float, default=1.0)
    parser.add_argument('--ev21_trust_initial', type=float, default=0.5)
    parser.add_argument('--ev21_trust_min', type=float, default=0.1)
    parser.add_argument('--ev21_trust_max', type=float, default=1.0)
    parser.add_argument('--ev21_trust_grow', type=float, default=1.1)
    parser.add_argument('--ev21_trust_shrink', type=float, default=0.5)
    parser.add_argument('--ev21_overall_tolerance', type=float, default=0.01)
    parser.add_argument('--ev21_worst_tolerance', type=float, default=0.01)
    parser.add_argument('--nv_dual_eta', type=float, default=4.0)
    parser.add_argument('--nv_fairness_priority', type=float, default=0.8)
    parser.add_argument('--nv_audit_ema_decay', type=float, default=0.8)
    parser.add_argument('--nv_confidence_z', type=float, default=1.0)
    parser.add_argument('--nv_trust_initial', type=float, default=0.5)
    parser.add_argument('--nv_trust_min', type=float, default=0.1)
    parser.add_argument('--nv_trust_max', type=float, default=1.0)
    parser.add_argument('--nv_trust_grow', type=float, default=1.1)
    parser.add_argument('--nv_trust_shrink', type=float, default=0.5)
    parser.add_argument('--nv_overall_tolerance', type=float, default=0.01)
    parser.add_argument('--nv_worst_tolerance', type=float, default=0.01)
    parser.add_argument('--nv_max_client_weight', type=float, default=0.7)
    parser.add_argument('--nv_min_weight_ratio', type=float, default=0.1)
    parser.add_argument('--nv_warmup_rounds', type=int, default=5)
    parser.add_argument('--nv_deployment_weights', default='7,20,5',
                        help='predeclared site prevalence weights')
    parser.add_argument('--nv2_min_reliability', type=float, default=0.5)
    parser.add_argument('--nv2_ea_tolerance', type=float, default=0.01)
    parser.add_argument('--nv3_ea_target', type=float, default=0.05)
    parser.add_argument('--nv3_ea_eta', type=float, default=0.5)
    parser.add_argument('--nv3_warmup_rounds', type=int, default=3)
    parser.add_argument('--nv3_max_client_weight', type=float, default=0.7)
    parser.add_argument('--nv3_min_weight_ratio', type=float, default=0.3)
    parser.add_argument('--spuv3_ea_target_gap', type=float, default=0.05,
                        help='target audited training-set EA')
    parser.add_argument('--spuv3_ea_hysteresis', type=float, default=0.01,
                        help='no-update band around the v3 EA gap target')
    parser.add_argument('--spuv3_ea_dual_lr', type=float, default=2.0,
                        help='signed update rate for the adaptive EA weight')
    parser.add_argument('--spuv3_ea_min_weight', type=float, default=0.0,
                        help='minimum adaptive EA multiplier')
    parser.add_argument('--spuv3_ea_max_weight', type=float, default=10.0,
                        help='maximum adaptive EA multiplier')
    parser.add_argument('--spuv3_ea_initial_weight', type=float, default=1.0,
                        help='initial adaptive EA multiplier before audits')
    parser.add_argument('--spuv3_ea_ema_decay', type=float, default=0.8,
                        help='EMA decay for audited training-set EA bounds')
    parser.add_argument('--spuv3_ea_warmup', type=int, default=1,
                        help='audits required before adapting the EA weight')
    parser.add_argument('--spuv3_ea_point_signal', type=float, default=0.25,
                        help='fractional point-estimate signal when EA bounds overlap the target band')
    parser.add_argument('--fedlwr_similarity_min', type=float, default=1e-4,
                        help='official Fed-LWR lower clipping bound for CKA')
    parser.add_argument('--fedlwr_similarity_max', type=float, default=0.99,
                        help='official Fed-LWR upper clipping bound for CKA')
    parser.add_argument('--fedlwr_epsilon', type=float, default=1e-9,
                        help='numerical stability constant for Fed-LWR')
    parser.add_argument('--spuv4_cka_strength', type=float, default=0.5,
                        help='maximum v4 blend strength for layer-wise CKA assistance')
    parser.add_argument('--spuv4_cka_ema_decay', type=float, default=0.8,
                        help='EMA decay for v4 layer-wise CKA weights')
    parser.add_argument('--spuv4_cka_kappa', type=float, default=20.0,
                        help='effective sample size at half v4 CKA reliability')
    parser.add_argument('--spuv4_cka_warmup', type=int, default=3,
                        help='aggregation rounds before enabling v4 CKA assistance')
    parser.add_argument('--spuv4_cka_max_factor', type=float, default=1.25,
                        help='symmetric multiplicative bound around each v2 layer weight')
    parser.add_argument('--spuv5_ea_target', type=float, default=0.06,
                        help='target audited training-set equal-accuracy gap')
    parser.add_argument('--spuv5_ea_hysteresis', type=float, default=0.005,
                        help='no-update band around the v5 EA target')
    parser.add_argument('--spuv5_ea_warmup', type=int, default=1,
                        help='audits required before activating the EA constraint')
    parser.add_argument('--spuv5_overall_fixed_floor', type=float, default=-1.0,
                        help='pre-registered overall Dice LCB floor; -1 calibrates')
    parser.add_argument('--spuv5_worst_fixed_floor', type=float, default=-1.0,
                        help='pre-registered worst-site Dice LCB floor; -1 calibrates')
    parser.add_argument('--spuv5_floor_tolerance', type=float, default=0.01)
    parser.add_argument('--spuv5_floor_warmup', type=int, default=10)
    parser.add_argument('--spuv5_floor_window', type=int, default=3)
    parser.add_argument('--spuv5_ea_dual_lr', type=float, default=2.0)
    parser.add_argument('--spuv5_overall_dual_lr', type=float, default=2.0)
    parser.add_argument('--spuv5_worst_dual_lr', type=float, default=2.0)
    parser.add_argument('--spuv5_dual_max', type=float, default=20.0)
    parser.add_argument('--spuv5_ea_rho', type=float, default=1.0)
    parser.add_argument('--spuv5_overall_rho', type=float, default=1.0)
    parser.add_argument('--spuv5_worst_rho', type=float, default=1.0)
    parser.add_argument('--spuv5_temperature', type=float, default=0.02,
                        help='legacy compatibility; v5 exact extrema do not use temperature')
    parser.add_argument('--spuv5_audit_ema_decay', type=float, default=0.8)
    parser.add_argument('--spuv5_safety_max_ratio', type=float, default=0.5,
                        help='maximum safety-gradient norm relative to MGDA gradient')
    parser.add_argument('--spuv5_enable_rollback', type=int, default=1,
                        help='interpolate rejected global updates back to the safe model')
    parser.add_argument('--spuv5_rollback_steps', type=int, default=8)
    parser.add_argument('--spuv6_ea_target', type=float, default=0.05,
                        help='primary audited Dice-EA target')
    parser.add_argument('--spuv6_weight_mode', choices=('adaptive', 'manual'),
                        default='adaptive')
    parser.add_argument('--spuv6_ea_tolerance', type=float, default=0.005,
                        help='EA confidence band used by lexicographic selection')
    parser.add_argument('--spuv6_warmup', type=int, default=2,
                        help='audit rounds before fairness-first control')
    parser.add_argument('--spuv6_initial_weight', type=float, default=1.0)
    parser.add_argument('--spuv6_dual_lr', type=float, default=2.0)
    parser.add_argument('--spuv6_min_weight', type=float, default=0.25)
    parser.add_argument('--spuv6_max_weight', type=float, default=10.0)
    parser.add_argument('--spuv6_rho', type=float, default=1.0)
    parser.add_argument('--spuv6_task_ratio', type=float, default=0.25,
                        help='secondary task-gradient share under active fairness')
    parser.add_argument('--spuv6_aggregation_beta', type=float, default=2.0,
                        help='risk sensitivity of equal-prior client aggregation')
    parser.add_argument('--spuv6_max_client_weight', type=float, default=0.65)
    parser.add_argument('--spuv6_rollback_steps', type=int, default=8)
    

    # init args
    args = parser.parse_args()
    if args.sample_seed is None:
        args.sample_seed = args.seed
    if not 0 < args.sample_ratio <= 1:
        parser.error('--sample_ratio must be in (0, 1]')
    if not 0 < args.spuv2_audit_confidence < 1:
        parser.error('--spuv2_audit_confidence must be in (0, 1)')
    if args.spuv2_audit_bootstrap_samples < 1:
        parser.error('--spuv2_audit_bootstrap_samples must be positive')
    if args.spuv2_floor_warmup < 1 or args.spuv2_floor_window < 1:
        parser.error('--spuv2_floor_warmup and --spuv2_floor_window must be positive')
    if args.spuv2_floor_window > args.spuv2_floor_warmup:
        parser.error('--spuv2_floor_window cannot exceed --spuv2_floor_warmup')
    if args.spuv2_audit_repeats < 1:
        parser.error('--spuv2_audit_repeats must be positive')
    if args.spuv2_floor_temperature <= 0:
        parser.error('--spuv2_floor_temperature must be positive')
    if args.spuv2_dual_lr < 0 or args.spuv2_dual_max < 0:
        parser.error('--spuv2_dual_lr and --spuv2_dual_max cannot be negative')
    if args.spuv2_fixed_floor > 1:
        parser.error('--spuv2_fixed_floor cannot exceed 1')
    if not 0 <= args.spuv21_gap_target <= 1:
        parser.error('--spuv21_gap_target must be in [0, 1]')
    if not 0 <= args.spuv21_gap_hysteresis <= 1:
        parser.error('--spuv21_gap_hysteresis must be in [0, 1]')
    if not 0 <= args.spuv21_audit_ema_decay < 1:
        parser.error('--spuv21_audit_ema_decay must be in [0, 1)')
    if not 0 < args.spuv21_secondary_task_ratio <= 1:
        parser.error('--spuv21_secondary_task_ratio must be in (0, 1]')
    if not 0 < args.spuv21_strong_task_ratio <= 1:
        parser.error('--spuv21_strong_task_ratio must be in (0, 1]')
    if not 0 <= args.spuv21_min_evidence <= 1:
        parser.error('--spuv21_min_evidence must be in [0, 1]')
    if not 0 < args.spuv21_performance_tolerance <= 1:
        parser.error('--spuv21_performance_tolerance must be in (0, 1]')
    if args.spuv21_performance_warmup < 1:
        parser.error('--spuv21_performance_warmup must be at least 1')
    if args.spuv22_confirm_rounds < 1 or args.spuv22_release_rounds < 1:
        parser.error('v2-2 confirm and release rounds must be positive')
    if not 0 < args.spuv22_weak_probability <= 1:
        parser.error('--spuv22_weak_probability must be in (0, 1]')
    if not 0 <= args.spuv22_trust_min <= args.spuv22_trust_max <= 1:
        parser.error('v2-2 trust bounds must satisfy 0 <= min <= max <= 1')
    if args.spuv22_trust_grow < 1:
        parser.error('--spuv22_trust_grow must be at least 1')
    if not 0 < args.spuv22_trust_shrink <= 1:
        parser.error('--spuv22_trust_shrink must be in (0, 1]')
    if args.spuv22_decline_rounds < 1:
        parser.error('--spuv22_decline_rounds must be positive')
    if args.spuv22_decline_tolerance < 0:
        parser.error('--spuv22_decline_tolerance cannot be negative')
    if args.spuv23_confirm_rounds < 1 or args.spuv23_release_rounds < 1:
        parser.error('v2-3 confirm and release rounds must be positive')
    if not 0 < args.spuv23_weak_probability <= 1:
        parser.error('--spuv23_weak_probability must be in (0, 1]')
    if args.spuv23_audit_folds < 2:
        parser.error('--spuv23_audit_folds must be at least 2')
    if not 0 < args.spuv23_fold_agreement <= 1:
        parser.error('--spuv23_fold_agreement must be in (0, 1]')
    if not 0 <= args.spuv23_trust_min <= args.spuv23_trust_max <= 1:
        parser.error('v2-3 trust bounds must satisfy 0 <= min <= max <= 1')
    if args.spuv23_trust_grow < 1:
        parser.error('--spuv23_trust_grow must be at least 1')
    if not 0 < args.spuv23_trust_shrink <= 1:
        parser.error('--spuv23_trust_shrink must be in (0, 1]')
    if not 0 <= args.spuv23_accept_ratio <= args.spuv23_grow_ratio:
        parser.error('v2-3 acceptance ratios must satisfy 0 <= accept <= grow')
    if args.spuv23_performance_tolerance < 0:
        parser.error('--spuv23_performance_tolerance cannot be negative')
    if not 0 <= args.spuv23_budget_low <= args.spuv23_budget_mid <= args.spuv23_budget_high <= args.spuv23_trust_max:
        parser.error('v2-3 budgets must be ordered within the trust maximum')
    if not 0 < args.spuv24_weak_probability <= 1:
        parser.error('--spuv24_weak_probability must be in (0, 1]')
    if args.spuv24_weak_confirm_rounds < 1:
        parser.error('--spuv24_weak_confirm_rounds must be positive')
    if not 0 <= args.spuv24_min_gap <= 1:
        parser.error('--spuv24_min_gap must be in [0, 1]')
    if args.spuv24_gap_scale <= 0:
        parser.error('--spuv24_gap_scale must be positive')
    if not 0 < args.spuv24_high_probability <= 1:
        parser.error('--spuv24_high_probability must be in (0, 1]')
    if args.spuv24_high_confirm_rounds < 1:
        parser.error('--spuv24_high_confirm_rounds must be positive')
    if not 0 <= args.spuv24_high_restraint_ratio <= 1:
        parser.error('--spuv24_high_restraint_ratio must be in [0, 1]')
    if min(args.spuv24_overall_tolerance,
           args.spuv24_worst_tolerance) < 0:
        parser.error('v2-4 non-degradation tolerances cannot be negative')
    if args.spuv24_rollback_on_violation not in (0, 1):
        parser.error('--spuv24_rollback_on_violation must be 0 or 1')
    if not 0 <= args.ev1_ea_target <= 1:
        parser.error('--ev1_ea_target must be in [0, 1]')
    if not 0 <= args.ev1_ea_hysteresis <= 1:
        parser.error('--ev1_ea_hysteresis must be in [0, 1]')
    if args.ev1_warmup < 0 or args.ev1_aggregation_warmup < 0:
        parser.error('EV1 warmup values cannot be negative')
    if args.ev1_worst_weight < 0:
        parser.error('--ev1_worst_weight cannot be negative')
    if min(args.ev1_temperature, args.ev1_aggregation_temperature,
           args.ev1_eps) <= 0:
        parser.error('EV1 temperatures and epsilon must be positive')
    if not 0 <= args.ev1_secondary_task_ratio <= 1:
        parser.error('--ev1_secondary_task_ratio must be in [0, 1]')
    if args.ev1_aggregation_beta < 0:
        parser.error('--ev1_aggregation_beta cannot be negative')
    if not 1.0 / 3.0 <= args.ev1_max_client_weight <= 1:
        parser.error('--ev1_max_client_weight must be in [1/3, 1]')
    if not 0 <= args.ev1_ema_decay < 1:
        parser.error('--ev1_ema_decay must be in [0, 1)')
    if args.ev1_grad_clip <= 0:
        parser.error('--ev1_grad_clip must be positive')
    if not 0 <= args.ev11_audit_ema_decay < 1:
        parser.error('--ev11_audit_ema_decay must be in [0, 1)')
    if args.ev11_confidence_z < 0:
        parser.error('--ev11_confidence_z cannot be negative')
    if not (0 <= args.ev11_trust_min <= args.ev11_trust_initial
            <= args.ev11_trust_max <= 1):
        parser.error('EV1-1 trust values must be ordered in [0, 1]')
    if args.ev11_trust_grow < 1:
        parser.error('--ev11_trust_grow must be at least 1')
    if not 0 < args.ev11_trust_shrink <= 1:
        parser.error('--ev11_trust_shrink must be in (0, 1]')
    if min(args.ev11_overall_tolerance, args.ev11_worst_tolerance) < 0:
        parser.error('EV1-1 non-degradation tolerances cannot be negative')
    if args.ev12_weak_power < 1:
        parser.error('--ev12_weak_power must be at least 1')
    if not 0 <= args.ev12_max_strong_restraint < 1:
        parser.error('--ev12_max_strong_restraint must be in [0, 1)')
    if args.ev12_ea_scale <= 0:
        parser.error('--ev12_ea_scale must be positive')
    if args.ev12_ea_acceptance_slack < 0:
        parser.error('--ev12_ea_acceptance_slack cannot be negative')
    if args.ev12_warmup_rounds < 1:
        parser.error('--ev12_warmup_rounds must be positive')
    if args.qv1_q < 0:
        parser.error('--qv1_q cannot be negative')
    if args.qv1_warmup_rounds < 1:
        parser.error('--qv1_warmup_rounds must be positive')
    if args.qv1_improvement_target <= 0:
        parser.error('--qv1_improvement_target must be positive')
    if args.qv1_progress_window < 1:
        parser.error('--qv1_progress_window must be positive')
    if args.qv1_success_rounds < 1:
        parser.error('--qv1_success_rounds must be positive')
    if not 0 < args.qv1_min_weak_control <= 1:
        parser.error('--qv1_min_weak_control must be in (0, 1]')
    if args.qv1_max_risk_gain < 0:
        parser.error('--qv1_max_risk_gain cannot be negative')
    if not 0 <= args.qv1_min_active_strength <= 1:
        parser.error('--qv1_min_active_strength must be in [0, 1]')
    if min(args.qv1_overall_weight, args.qv1_worst_weight,
           args.qv1_ea_weight) < 0:
        parser.error('qV1 rollback weights cannot be negative')
    if args.qv1_overall_weight + args.qv1_worst_weight + args.qv1_ea_weight <= 0:
        parser.error('qV1 rollback weights cannot all be zero')
    if args.qv1_ea_tolerance <= 0:
        parser.error('--qv1_ea_tolerance must be positive')
    if args.qv1_score_patience < 1:
        parser.error('--qv1_score_patience must be positive')
    if args.qv1_rollback_streak_limit < 1:
        parser.error('--qv1_rollback_streak_limit must be positive')
    if args.qv1_recovery_rounds < 1:
        parser.error('--qv1_recovery_rounds must be positive')
    if not 0 <= args.qv2s_gap_ema_decay < 1:
        parser.error('--qv2s_gap_ema_decay must be in [0, 1)')
    if not 0 <= args.qv2r_gap_ema_decay < 1:
        parser.error('--qv2r_gap_ema_decay must be in [0, 1)')
    if not 0 < args.qv2r_gap_step_limit <= 2:
        parser.error('--qv2r_gap_step_limit must be in (0, 2]')
    if args.qv2r_gap_confirm_rounds < 1:
        parser.error('--qv2r_gap_confirm_rounds must be positive')
    if args.qv2r_uncertainty_ratio < 0:
        parser.error('--qv2r_uncertainty_ratio cannot be negative')
    if not 0 <= args.qv2r2_gap_ema_decay < 1:
        parser.error('--qv2r2_gap_ema_decay must be in [0, 1)')
    if not 0 < args.qv2r2_gap_step_limit <= 2:
        parser.error('--qv2r2_gap_step_limit must be in (0, 2]')
    if args.qv2r2_gap_confirm_rounds < 1:
        parser.error('--qv2r2_gap_confirm_rounds must be positive')
    if args.qv2r2_uncertainty_ratio < 0:
        parser.error('--qv2r2_uncertainty_ratio cannot be negative')
    if not 0 <= args.qv2r2_weight_ema_decay < 1:
        parser.error('--qv2r2_weight_ema_decay must be in [0, 1)')
    if not 0 < args.qv2r2_weight_step_limit <= 1:
        parser.error('--qv2r2_weight_step_limit must be in (0, 1]')
    if args.qv3_weight_scale <= 0:
        parser.error('--qv3_weight_scale must be positive')
    if not 0 < args.qv3_max_fairness_share <= 1:
        parser.error('--qv3_max_fairness_share must be in (0, 1]')
    if args.qv3_client_cap_multiplier < 1:
        parser.error('--qv3_client_cap_multiplier must be at least 1')
    if not 0 <= args.qv3_min_ea_target <= 1:
        parser.error('--qv3_min_ea_target must be in [0, 1]')
    if args.qv3_uncertainty_scale < 0:
        parser.error('--qv3_uncertainty_scale cannot be negative')
    if args.qv3_case_batch_size < 1:
        parser.error('--qv3_case_batch_size must be positive')
    if not 0 <= args.qv3_range_mix <= 1:
        parser.error('--qv3_range_mix must be in [0, 1]')
    if not 0 <= args.qv4_consistent_range_mix <= 1:
        parser.error('--qv4_consistent_range_mix must be in [0, 1]')
    if not args.qv4_consistent_range_mix <= args.qv4_conflict_range_mix <= 1:
        parser.error('--qv4_conflict_range_mix must be between the '
                     'consistent mix and 1')
    if not 0 <= args.qv4_mix_ema_decay < 1:
        parser.error('--qv4_mix_ema_decay must be in [0, 1)')
    if args.av1_case_batch_size < 1:
        parser.error('--av1_case_batch_size must be positive')
    if args.av1_client_cap_multiplier < 1:
        parser.error('--av1_client_cap_multiplier must be at least 1')
    if args.ev2_afl_eta < 0:
        parser.error('--ev2_afl_eta cannot be negative')
    if args.afl_eta < 0:
        parser.error('--afl_eta cannot be negative')
    if args.qffl_q < 0:
        parser.error('--qffl_q cannot be negative')
    if not 0 <= args.fedmgda_min_weight <= 1.0 / 3.0:
        parser.error('--fedmgda_min_weight must be in [0, 1/3]')
    if args.fcfl_beta < 0:
        parser.error('--fcfl_beta cannot be negative')
    if args.fedheal_alignment_floor <= 0:
        parser.error('--fedheal_alignment_floor must be positive')
    if args.fedce_offset <= 0:
        parser.error('--fedce_offset must be positive')
    if args.fundus_eval_split == 'val' and not args.fundus_train_only:
        parser.error('fundus validation requires --fundus_train_only 1')
    if args.isic_test_batch_size < 1:
        parser.error('--isic_test_batch_size must be positive')
    if args.isic_test_workers < 0:
        parser.error('--isic_test_workers cannot be negative')
    if not 0 <= args.ev2_afl_blend <= 1:
        parser.error('--ev2_afl_blend must be in [0, 1]')
    if not 0 <= args.ev2_afl_relax <= 1:
        parser.error('--ev2_afl_relax must be in [0, 1]')
    if not 0 <= args.ev2_min_weight_ratio <= 1:
        parser.error('--ev2_min_weight_ratio must be in [0, 1]')
    if not 0 <= args.ev3_cka_strength <= 1:
        parser.error('--ev3_cka_strength must be in [0, 1]')
    if not 0 <= args.ev3_cka_ema_decay < 1:
        parser.error('--ev3_cka_ema_decay must be in [0, 1)')
    if args.ev3_cka_kappa < 0 or args.ev3_cka_warmup < 0:
        parser.error('EV3 kappa and warmup cannot be negative')
    if args.ev3_cka_max_factor < 1:
        parser.error('--ev3_cka_max_factor must be at least 1')
    if not 0 <= args.ev3_weak_floor_ratio <= 1:
        parser.error('--ev3_weak_floor_ratio must be in [0, 1]')
    if not 0 <= args.ev21_fairness_ratio <= 1:
        parser.error('--ev21_fairness_ratio must be in [0, 1]')
    if not 0 <= args.ev21_audit_ema_decay < 1:
        parser.error('--ev21_audit_ema_decay must be in [0, 1)')
    if not 0 <= args.ev21_mixture_decay <= 1:
        parser.error('--ev21_mixture_decay must be in [0, 1]')
    if args.ev21_confidence_z < 0:
        parser.error('--ev21_confidence_z cannot be negative')
    if not 0 <= args.ev21_trust_min <= args.ev21_trust_initial <= args.ev21_trust_max <= 1:
        parser.error('EV2-1 trust values must be ordered in [0, 1]')
    if args.ev21_trust_grow < 1:
        parser.error('--ev21_trust_grow must be at least 1')
    if not 0 < args.ev21_trust_shrink <= 1:
        parser.error('--ev21_trust_shrink must be in (0, 1]')
    if min(args.ev21_overall_tolerance, args.ev21_worst_tolerance) < 0:
        parser.error('EV2-1 non-degradation tolerances cannot be negative')
    if args.nv_dual_eta < 0:
        parser.error('--nv_dual_eta cannot be negative')
    if not 0 <= args.nv_fairness_priority <= 1:
        parser.error('--nv_fairness_priority must be in [0, 1]')
    if not 0 <= args.nv_audit_ema_decay < 1:
        parser.error('--nv_audit_ema_decay must be in [0, 1)')
    if args.nv_confidence_z < 0:
        parser.error('--nv_confidence_z cannot be negative')
    if not 0 <= args.nv_trust_min <= args.nv_trust_initial <= args.nv_trust_max <= 1:
        parser.error('NV trust values must be ordered in [0, 1]')
    if args.nv_trust_grow < 1 or not 0 < args.nv_trust_shrink <= 1:
        parser.error('NV trust grow/shrink values are invalid')
    if min(args.nv_overall_tolerance, args.nv_worst_tolerance) < 0:
        parser.error('NV non-degradation tolerances cannot be negative')
    if not 1.0 / 3.0 <= args.nv_max_client_weight <= 1:
        parser.error('--nv_max_client_weight must be in [1/3, 1]')
    if not 0 <= args.nv_min_weight_ratio <= 1:
        parser.error('--nv_min_weight_ratio must be in [0, 1]')
    if args.nv_warmup_rounds < 0:
        parser.error('--nv_warmup_rounds cannot be negative')
    if not 0 <= args.nv2_min_reliability <= 1:
        parser.error('--nv2_min_reliability must be in [0, 1]')
    if args.nv2_ea_tolerance < 0:
        parser.error('--nv2_ea_tolerance cannot be negative')
    if not 0 <= args.nv3_ea_target <= 1 or args.nv3_ea_eta < 0:
        parser.error('NV3 EA target/step are invalid')
    if args.nv3_warmup_rounds < 0:
        parser.error('--nv3_warmup_rounds cannot be negative')
    if not 1.0 / 3.0 <= args.nv3_max_client_weight <= 1:
        parser.error('--nv3_max_client_weight must be in [1/3, 1]')
    if not 0 <= args.nv3_min_weight_ratio <= 1:
        parser.error('--nv3_min_weight_ratio must be in [0, 1]')
    if not 0 <= args.spuv3_ea_target_gap <= 1:
        parser.error('--spuv3_ea_target_gap must be in [0, 1]')
    if not 0 <= args.spuv3_ea_hysteresis <= 1:
        parser.error('--spuv3_ea_hysteresis must be in [0, 1]')
    if args.spuv3_ea_dual_lr < 0:
        parser.error('--spuv3_ea_dual_lr cannot be negative')
    if args.spuv3_ea_min_weight < 0:
        parser.error('--spuv3_ea_min_weight cannot be negative')
    if args.spuv3_ea_max_weight < args.spuv3_ea_min_weight:
        parser.error('--spuv3_ea_max_weight cannot be below the minimum')
    if not 0 <= args.spuv3_ea_ema_decay < 1:
        parser.error('--spuv3_ea_ema_decay must be in [0, 1)')
    if args.spuv3_ea_warmup < 1:
        parser.error('--spuv3_ea_warmup must be positive')
    if not 0 <= args.spuv3_ea_point_signal <= 1:
        parser.error('--spuv3_ea_point_signal must be in [0, 1]')
    if not 0 <= args.fedlwr_similarity_min < args.fedlwr_similarity_max <= 1:
        parser.error('Fed-LWR similarity bounds must satisfy 0 <= min < max <= 1')
    if args.fedlwr_epsilon <= 0:
        parser.error('--fedlwr_epsilon must be positive')
    if not 0 <= args.spuv4_cka_strength <= 1:
        parser.error('--spuv4_cka_strength must be in [0, 1]')
    if not 0 <= args.spuv4_cka_ema_decay < 1:
        parser.error('--spuv4_cka_ema_decay must be in [0, 1)')
    if args.spuv4_cka_kappa < 0 or args.spuv4_cka_warmup < 0:
        parser.error('v4 CKA kappa and warmup cannot be negative')
    if args.spuv4_cka_max_factor < 1:
        parser.error('--spuv4_cka_max_factor must be at least 1')
    if not 0 <= args.spuv5_ea_target <= 1:
        parser.error('--spuv5_ea_target must be in [0, 1]')
    if not 0 <= args.spuv5_ea_hysteresis <= 1:
        parser.error('--spuv5_ea_hysteresis must be in [0, 1]')
    if args.spuv5_ea_warmup < 1:
        parser.error('--spuv5_ea_warmup must be positive')
    v5_fixed_floors = (
        args.spuv5_overall_fixed_floor, args.spuv5_worst_fixed_floor
    )
    if any(value != -1.0 and not 0.0 <= value <= 1.0
           for value in v5_fixed_floors):
        parser.error('v5 fixed Dice floors must be -1 or lie in [0, 1]')
    if args.spuv5_floor_tolerance < 0:
        parser.error('--spuv5_floor_tolerance cannot be negative')
    if args.spuv5_floor_warmup < 1 or args.spuv5_floor_window < 1:
        parser.error('v5 floor warmup and window must be positive')
    if args.spuv5_floor_window > args.spuv5_floor_warmup:
        parser.error('v5 floor window cannot exceed its warmup')
    if min(args.spuv5_ea_dual_lr, args.spuv5_overall_dual_lr,
           args.spuv5_worst_dual_lr, args.spuv5_dual_max) < 0:
        parser.error('v5 dual rates and maximum cannot be negative')
    if min(args.spuv5_ea_rho, args.spuv5_overall_rho,
           args.spuv5_worst_rho) < 0:
        parser.error('v5 augmented penalties cannot be negative')
    if args.spuv5_temperature <= 0:
        parser.error('--spuv5_temperature must be positive')
    if not 0 <= args.spuv5_audit_ema_decay < 1:
        parser.error('--spuv5_audit_ema_decay must be in [0, 1)')
    if args.spuv5_safety_max_ratio < 0:
        parser.error('--spuv5_safety_max_ratio cannot be negative')
    if args.spuv5_rollback_steps < 1:
        parser.error('--spuv5_rollback_steps must be positive')
    if args.spuv5_enable_rollback not in (0, 1):
        parser.error('--spuv5_enable_rollback must be 0 or 1')
    if args.method in ('spuflexfairv5', 'spuflexfair_v5') and args.penalty_weight < 0:
        parser.error('v5 manual EA weight cannot be negative')
    if not 0 <= args.spuv6_ea_target <= 1:
        parser.error('--spuv6_ea_target must be in [0, 1]')
    if not 0 <= args.spuv6_ea_tolerance <= 1:
        parser.error('--spuv6_ea_tolerance must be in [0, 1]')
    if args.spuv6_warmup < 1 or args.spuv6_rollback_steps < 1:
        parser.error('v6 warmup and rollback steps must be positive')
    if min(args.spuv6_initial_weight, args.spuv6_dual_lr,
           args.spuv6_min_weight, args.spuv6_max_weight,
           args.spuv6_rho, args.spuv6_aggregation_beta) < 0:
        parser.error('v6 weights and rates cannot be negative')
    if not args.spuv6_min_weight <= args.spuv6_initial_weight <= args.spuv6_max_weight:
        parser.error('v6 initial weight must lie between its bounds')
    if not 0 <= args.spuv6_task_ratio <= 1:
        parser.error('--spuv6_task_ratio must be in [0, 1]')
    if not 0 < args.spuv6_max_client_weight <= 1:
        parser.error('--spuv6_max_client_weight must be in (0, 1]')
    if args.spuv6_weight_mode == 'manual' and args.penalty_weight <= 0:
        parser.error('v6 manual fairness weight must be positive')
    
    # Random Seed Fixed
    if args.deterministic_training:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    

    # auto detect site_num
    arr = []
    if args.use_private_dataset:
        arr = [args.shengfuyou, args.newzhongda, args.newzhongzhong, args.newzhongyi]
    elif args.use_public_dataset and args.public_dataset == 'fundus':
        arr = [True, True, True]
    elif args.use_public_dataset and args.public_dataset == 'cervical':
        arr = [True, True, True, True]
    elif args.use_public_dataset and args.public_dataset == 'prostate':
        arr = [True] * 6
    elif args.use_public_dataset and args.public_dataset == 'isic':
        arr = [True] * 4
    elif args.use_public_dataset:
        arr = [args.kva, args.cvc]
    args.site_num = np.sum(arr)
    if args.method in ('spuflexfairv6', 'spuflexfair_v6'):
        if args.site_num < 2:
            parser.error('v6 requires at least two clients')
        if args.spuv6_max_client_weight < 1.0 / args.site_num:
            parser.error(
                'v6 maximum client weight is infeasible for the client count'
            )
    
    # auto detect and reset
    os.environ['CUDA_VISIBLE_DEVICES'] = args.target_GPU
    args.ft_lr = float(args.ft_lr)
    args.ft_epoch = int(args.ft_epoch)
    args.penalty_weight = float(args.penalty_weight)


    if args.method == 'fedavg':
        args.alg = 'fedavg'
        if args.fairness_step <= 0:
            args.fairness_step = 8
        weight = 0
    elif args.method == 'fednova':
        args.alg = 'fednova'
        weight = args.rho
    elif args.method == 'fedprox':
        args.alg = 'fedprox'
        weight = args.miu
    elif args.method == 'scaffold':
        args.alg = 'scaffold'
        weight = args.c_lr
    elif args.method == 'fairmixup':
        args.alg = 'fairmixup'
        weight = args.penalty_weight
    elif args.method == 'fairfed':
        args.alg = 'fairfed'
        weight = args.beta
    elif args.method == 'flexfair':
        args.alg = 'fedavg'
        args.fairness_mode = 1
        args.fairness_baseline = 'rex'
        args.use_weight = 1
        # This is mathematically equivalent to the joint backward pass but
        # avoids retaining one full computation graph per client.
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'spuflexfair':
        args.alg = 'spuflexfair'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('spuflexfairv1', 'spuflexfair_v1'):
        args.alg = 'spuflexfairv1'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('spuflexfairv2', 'spuflexfair_v2'):
        args.alg = 'spuflexfairv2'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in (
            'spuflexfairv21', 'spuflexfair_v21', 'spuflexfairv2-1'):
        args.alg = 'spuflexfairv21'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in (
            'spuflexfairv22', 'spuflexfair_v22', 'spuflexfairv2-2'):
        args.alg = 'spuflexfairv22'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in (
            'spuflexfairv23', 'spuflexfair_v23', 'spuflexfairv2-3'):
        args.alg = 'spuflexfairv23'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in (
            'spuflexfairv24', 'spuflexfair_v24', 'spuflexfairv2-4'):
        args.alg = 'spuflexfairv24'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('spuflexfairv3', 'spuflexfair_v3'):
        args.alg = 'spuflexfairv3'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = 'adaptive'
    elif args.method in ('spuflexfairv4', 'spuflexfair_v4'):
        args.alg = 'spuflexfairv4'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('spuflexfairv5', 'spuflexfair_v5'):
        args.alg = 'spuflexfairv5'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('spuflexfairv6', 'spuflexfair_v6'):
        args.alg = 'spuflexfairv6'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = (
            args.penalty_weight
            if args.spuv6_weight_mode == 'manual' else 'adaptive'
        )
    elif args.method == 'ev1':
        valid_ev1_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
        )
        if not valid_ev1_config:
            parser.error('EV1 requires registered fundus, prostate, polyp, '
                         'or cervical data')
        args.alg = 'ev1'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('ev1-1', 'ev11'):
        valid_ev11_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_ev11_config:
            parser.error('EV1-1 requires fundus sample_ratio 0.4/1 or '
                         'a registered polyp small-data split')
        args.alg = 'ev11'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('ev1-2', 'ev12'):
        valid_ev12_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_ev12_config:
            parser.error('EV1-2 requires fundus sample_ratio 0.4/1 or '
                         'a registered polyp small-data split')
        args.alg = 'ev12'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'qv1':
        valid_qv1_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_qv1_config:
            parser.error('qV1 requires registered fundus, prostate, or '
                         'polyp data')
        args.alg = 'qv1'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'qv2':
        valid_qv2_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'isic'
                and args.sample_ratio == 1.0)
        )
        if not valid_qv2_config:
            parser.error('qV2 requires registered fundus, prostate, polyp, '
                         'cervical, or ISIC data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv2'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('qv2-s', 'qv2s'):
        valid_qv2s_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
        )
        if not valid_qv2s_config:
            parser.error('qV2-S requires registered fundus, prostate, '
                         'polyp, or cervical data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv2s'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('qv2-r', 'qv2r'):
        valid_qv2r_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
        )
        if not valid_qv2r_config:
            parser.error('qV2-R requires registered fundus, prostate, '
                         'polyp, or cervical data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv2r'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('qv2-r2', 'qv2r2'):
        valid_qv2r2_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
        )
        if not valid_qv2r2_config:
            parser.error('qV2-R2 requires registered fundus, prostate, '
                         'polyp, or cervical data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv2r2'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'qv3':
        valid_qv3_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_qv3_config:
            parser.error('qV3 requires registered fundus, prostate, or '
                         'polyp data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv3'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'qv4':
        valid_qv4_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_qv4_config:
            parser.error('qV4 requires registered fundus, prostate, or '
                         'polyp data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv4'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('qv41', 'qv4-1'):
        valid_qv41_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
        )
        if not valid_qv41_config:
            parser.error('qV4-1 requires registered fundus, prostate, or '
                         'polyp data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'qv41'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'av1':
        valid_av1_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'prostate'
                and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and (args.sample_ratio in (0.01, 0.05, 0.1, 0.2)
                     or (args.polyp_natural_small_protocol
                         and args.sample_ratio == 1.0)))
            or (args.public_dataset == 'cervical'
                and args.sample_ratio == 1.0)
        )
        if not valid_av1_config:
            parser.error('AV1 requires registered fundus, prostate, polyp, '
                         'or cervical data')
        if args.qv2_gap_gain < 0:
            parser.error('--qv2_gap_gain cannot be negative')
        if args.qv2_gap_weight < 0:
            parser.error('--qv2_gap_weight cannot be negative')
        if not 0 < args.qv2_min_site_factor <= 1:
            parser.error('--qv2_min_site_factor must be in (0, 1]')
        args.alg = 'av1'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'ev2':
        valid_ev2_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio in (0.4, 1.0))
            or (args.public_dataset == 'polyp'
                and args.polyp_natural_small_protocol
                and args.sample_ratio == 1.0)
        )
        if not valid_ev2_config:
            parser.error('EV2 requires fundus sample_ratio 0.4/1')
        args.alg = 'ev2'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method == 'ev3':
        valid_ev3_config = (
            (args.public_dataset == 'fundus'
             and args.sample_ratio == 1.0)
            or (args.public_dataset == 'polyp'
                and args.polyp_natural_small_protocol
                and args.sample_ratio == 1.0)
        )
        if not valid_ev3_config:
            parser.error('EV3 requires full fundus data or a registered '
                         'polyp natural-small protocol split')
        args.alg = 'ev3'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.penalty_weight
    elif args.method in ('ev2-1', 'ev21'):
        valid_ev21_config = (
            args.public_dataset == 'fundus'
            and args.sample_ratio in (0.4, 1.0)
        )
        if not valid_ev21_config:
            parser.error('EV2-1 requires fundus sample_ratio 0.4/1')
        args.alg = 'ev21'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.ev21_fairness_ratio
    elif args.method == 'nv':
        if not (args.public_dataset == 'fundus'
                and args.sample_ratio == 1.0):
            parser.error('NV currently requires full fundus data')
        args.alg = 'nv'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.nv_fairness_priority
    elif args.method == 'nv2':
        if not (args.public_dataset == 'fundus'
                and args.sample_ratio == 1.0):
            parser.error('NV2 currently requires full fundus data')
        args.alg = 'nv2'
        args.fairness_mode = 0
        args.sequential_fairness_backward = 1
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.nv_fairness_priority
    elif args.method == 'nv3':
        if not (args.public_dataset == 'fundus'
                and args.sample_ratio == 1.0):
            parser.error('NV3 currently requires full fundus data')
        args.alg = 'nv3'
        if args.fairness_step <= 0:
            args.fairness_step = 8
        args.batch_size = 32
        weight = args.nv3_ea_eta
    elif args.method in ('afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal', 'fedce'):
        args.alg = 'performance_fair'
        if args.fairness_step <= 0:
            args.fairness_step = 8
        weight = 0
    elif args.method == 'fedlwr':
        args.alg = 'fedlwr'
        if args.fairness_step <= 0:
            args.fairness_step = 8
        weight = 0
    elif args.method in ('csage', 'csagev2', 'csagev3'):
        args.alg = 'csage'
        weight = args.csage_beta
        if args.method in ('csagev2', 'csagev3'):
            args.lr = args.csage_lr
        if args.method == 'csagev3':
            args.csage_beta = 0.1
            args.csage_ema_decay = 0.5
            args.csage_freeze_bn = 0
            weight = args.csage_beta
        # Keep the global communication budget identical across sample ratios.
        # Small-sample regularization is handled by the optimizer and aggregation
        # safeguards, not by silently shortening the experiment.
    
    ratio_tag = format(args.sample_ratio, '.6g').replace('.', 'p')
    if args.public_dataset == 'fundus':
        args.use_color_exchange = 0
        if args.sample_ratio == 1.0:
            args.savepath = f'../output/fundus_full/{args.method}/s{seed}_w{weight}/'
        else:
            args.savepath = (
                f'../output/fundus_small_sample/r{ratio_tag}/'
                f'{args.method}/s{seed}_w{weight}/'
            )
    elif args.public_dataset == 'cervical':
        args.use_color_exchange = 0
        if args.sample_ratio == 1.0:
            args.savepath = (
                f'../output/cervical_full/{args.method}/s{seed}_w{weight}/'
            )
        else:
            args.savepath = (
                f'../output/cervical_small_sample/r{ratio_tag}/'
                f'{args.method}/s{seed}_w{weight}/'
            )
    elif args.public_dataset == 'prostate':
        args.use_color_exchange = 0
        args.savepath = (
            f'../output/prostate_full/{args.method}/s{seed}_w{weight}/'
        )
    elif args.public_dataset == 'isic':
        args.use_color_exchange = 0
        args.savepath = (
            f'../output/isic5_synthetic/{args.method}/s{seed}_w{weight}/'
        )
    else:
        args.savepath = f'../output/public_small_sample/r{ratio_tag}/{args.method}/s{seed}_w{weight}/'
    if args.run_output_root:
        args.savepath = str(Path(args.run_output_root).resolve() / args.method /
                            f's{seed}_w{weight}') + os.sep
    t = Train(args)
    t.train()

