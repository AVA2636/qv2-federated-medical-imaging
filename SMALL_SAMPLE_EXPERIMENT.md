# FlexFair small-sample experiment

This experiment reduces each client's training set while keeping the complete
test set unchanged. CVC and Kvasir are sampled independently and
deterministically for every seed.

Default retained fractions are 1%, 5%, 10%, 25%, 50%, and 100%. With the
official 550/900 training images, these correspond approximately to:

| Fraction | CVC | Kvasir |
|---:|---:|---:|
| 1% | 6 | 9 |
| 5% | 28 | 45 |
| 10% | 55 | 90 |
| 25% | 138 | 225 |
| 50% | 275 | 450 |
| 100% | 550 | 900 |

Run the paired experiment from an environment with CUDA and the project's
dependencies installed:

```bash
python scripts/run_small_sample.py --data-root /path/to/data
python scripts/summarize_small_sample.py
```

Run the implemented C-SAGE-FL client-performance-fair method directly:

```bash
python src/FedPublicTrain.py --datapath /path/to/data/ \
  --test_data_path /path/to/data/ --method csage \
  --sample_ratio 0.1 --sample_seed 0 --seed 0
```

Run the small-sample-prioritized FlexFair implementation:

```bash
python src/FedPublicTrain.py --datapath /path/to/data/ \
  --test_data_path /path/to/data/ --method spuflexfair \
  --sample_ratio 0.1 --sample_seed 0 --seed 0 \
  --penalty_weight 5
```

SPU-FlexFair adds four safeguards to the original FlexFair training path:

1. sample-size-dependent shrinkage of site risks;
2. an uncertainty-aware smooth worst-site penalty;
3. a constrained MGDA update with a stronger task-gradient floor for tiny datasets;
4. sublinear, risk-aware server aggregation capped relative to FedAvg.

The main controls are `--spu_tau`, `--spu_ucb_z`, `--spu_rho`,
`--spu_a_small`, `--spu_sample_power`, and `--spu_aggregation_beta`.
The original `--penalty_weight` is treated as the maximum fairness strength;
the effective strength is reduced automatically for small samples and early rounds.

Run SPU-FlexFair v2, which uses Soft Dice as the differentiable fairness
surrogate and protects the weakest site's audited training Dice:

```bash
python src/FedPublicTrain.py --datapath /path/to/data/ \
  --test_data_path /path/to/data/ --method spuflexfairv2 \
  --sample_ratio 0.01 --sample_seed 0 --seed 0 \
  --penalty_weight 5
```

After each aggregation, including the final local epoch, v2 audits the global
model on every site's full local training set. It averages two fixed-seed
augmentations per image, obtains a one-sided bootstrap LCB for every site, and
forms a conservative soft minimum across sites. With the default adaptive
floor, `--spuv2_floor_warmup 10` waits for ten audits and permanently freezes
the median of the final three calibration audits as the self-baseline. The dual
variable follows the signed global constraint residual, so it rises on a
violation and relaxes after recovery. The floor never reads test metrics.

`--spuv2_fixed_floor` is not an ordinary Dice score. It must be the audited
conservative soft-min LCB produced with the same augmentation, bootstrap,
confidence, and temperature settings, for example from a matched FedAvg run.
Passing a reported hard Dice, a site mean Dice, or a minimum site Dice directly
mixes incompatible metrics. The default `-1` uses the adaptive self-baseline
and is not a FedAvg or test-Dice non-regression claim.

To pre-register a matched FedAvg floor, run FedAvg with
`--save_final_global_checkpoint 1`, then audit its final checkpoint with exactly the
same sample seed and v2 audit settings:

```bash
python scripts/audit_spuv2_fedavg_floor.py \
  --checkpoint /path/to/model_global-epoch=30 \
  --datapath /path/to/data/ --sample-ratio 0.01 --sample-seed 0 \
  --output /path/to/fedavg_floor_seed0.json
```

Use the JSON field `spuv2_fixed_floor` for the paired v2 run. The fixed floor
waits through `--spuv2_floor_warmup` audits before dual ascent begins, avoiding
an impossible cold-start constraint.

By default, plain FedAvg uses `--fedavg_match_spuv2_budget 1`: it adopts the
same site-specific batch size and the same number of local optimizer steps per
round as v2. This makes the paired baseline comparable at 1% data. Set it to
`0` only for legacy reproduction, not for a v2 non-regression baseline.

The safety metric remains a training-set Soft Dice surrogate. It does not by
itself guarantee non-regression of thresholded test Dice or reported EA; those
must still be verified on the held-out test sets.

V2 uses MGDA only to reconcile the task and EA-parity gradients. The
dual-controlled safety gradient is added afterward at its original magnitude,
then the combined update is gradient-clipped. Consequently, increasing the
dual variable can strengthen the safety correction instead of being canceled
by MGDA's fairness-gradient norm normalization.

SPU-FlexFair v3 removes the manually selected EA multiplier. Each audit and
bootstrap resample computes the same EA definition used in reporting: the
maximum site deviation from the sample-count-weighted overall Soft Dice. V3
smooths the resulting confidence bounds and applies a bounded signed dual
update. The EA weight rises only when
the conservative gap is above the target band, relaxes only when the gap is
confidently below the band, and otherwise stays unchanged. The adaptive signal
directly controls the task/EA share after gradient-norm normalization, so MGDA
cannot cancel it. V3 applies this controller only to the EA variance objective;
the worst-site floor dual and risk-aware server aggregation remain independent:

```bash
python src/FedPublicTrain.py --datapath /path/to/data/ \
  --test_data_path /path/to/data/ --method spuflexfairv3 \
  --sample_ratio 0.01 --sample_seed 0 --seed 0 \
  --spuv2_fixed_floor PRE_REGISTERED_FLOOR_VALUE
```

The main v3 controls are `--spuv3_ea_target_gap`,
`--spuv3_ea_hysteresis`, `--spuv3_ea_dual_lr`, and
`--spuv3_ea_max_weight`. `--penalty_weight` is not used by v3. The controller
reads training audits only and never adapts from the held-out test set.
Every run writes `v3_controller.csv` beside `args.txt`, recording the audited
EA bounds, adaptive weight, theoretical MGDA activation, actual per-site MGDA
task-weight mean/range and task-only fallback fraction, and the independent
floor state for each communication round. MGDA summaries include all local
updates since the previous synchronization. The final audit has no next round,
so its `effective_weight_next_round` cell is intentionally empty.
The formal 1% runner accepts only the pre-registered 30-epoch budget and treats
a run as complete only when all 30 controller audit records are present.
Floor metadata must also record the matching audit batch size; older floor JSON
files without that field must be regenerated from the matched FedAvg checkpoint.
When small-sample EA confidence bounds overlap the target band, v3 uses a
bounded 0.25 point-estimate signal from the smoothed raw EA. Clear confidence
bound violations retain priority and use the full residual. The controller CSV
records which signal source caused each update.

The main controls are `--csage_kappa` (small-client risk shrinkage),
`--csage_gamma` (sublinear sample-size weighting), `--csage_beta`
(fairness compensation), and `--csage_update_shrink` (local update shrinkage).

Use `--dry-run` to validate paths and print the experiment plan without
training. For a quick pipeline check, use one seed and one FlexFair weight:

```bash
python scripts/run_small_sample.py --data-root /path/to/data \
  --ratios 0.01,1.0 --seeds 0 --weights 5 --epochs 2
```

## Interpretation

The summary reports Dice, client-specific Dice, the paper's EA maximum gap,
the direct site gap, and their variation over seeds. Evidence of small-sample
failure should require both:

1. a substantial loss of Dice or increased variability as the fraction falls;
2. disappearance or reversal of FlexFair's fairness advantage over FedAvg.

Every FlexFair weight is reported separately. Do not select the best weight or
checkpoint using the test set. Pre-register a weight using the 100% condition
or introduce a separate validation set before making a confirmatory claim.

The original implementation hard-coded client sizes of 550 and 900. The
experiment code derives fairness batch sizes from the retained subsets, so the
fairness penalty remains active at small fractions.
