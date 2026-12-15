# FlexFair Paper-Style Comparison Protocol

## Status and source

This document is the primary experiment protocol. It replaces protocol v4.1.
The design follows Xing et al. (2025), *Achieving flexible fairness metrics in
federated medical imaging*. Protocol-v4.1 outputs remain historical audit
artifacts and must not be pooled with results produced by this protocol.

The paper does not use a validation split to select one configuration. It
evaluates multiple method-specific hyperparameter settings with five random
seeds on a fixed train/test split, reports the top 20 test results per seed,
and presents the accuracy-fairness trade-off as a Pareto front. This protocol
uses that same reporting structure.

## Fixed data split

- Train only on each site's fixed `train.txt`.
- Evaluate only on each site's fixed `test.txt`.
- Do not use `val.txt` for configuration selection.
- Do not combine `train.txt` and `val.txt`.
- All methods use identical split manifests.

For the full fundus experiment, the paper's site counts are:

| Site | Train | Test |
|---|---:|---:|
| CHASE-DB1 | 21 | 7 |
| DRIVE | 20 | 20 |
| STARE | 15 | 5 |

Constructed small-data experiments use their frozen site-stratified train/test
manifests, but otherwise use the same protocol.

## Matched training conditions

All methods use the same backbone, pretrained initialization, preprocessing,
augmentation, optimizer, learning-rate schedule, batch size, client set,
local-update budget, communication schedule, and 30 training epochs. Only a
method's declared method-specific parameter may vary.

Run one training process per GPU with data-loader workers fixed to zero.
Python, NumPy, PyTorch, CUDA, data order, augmentation, and model initialization
use the declared seed. Deterministic PyTorch and cuDNN execution remains enabled
to make a fixed configuration and seed reproducible.

## Hyperparameter experiments

Every listed configuration is a test experiment. There is no validation stage,
bootstrap selection, 95%/98% floor, supplemental validation branch, or selected
configuration manifest.

Candidate spaces are fixed before test results are read:

| Method | Parameter | Configurations |
|---|---|---|
| FedAvg | none | one fixed configuration |
| FlexFair | `penalty_weight` | 2, 4, 6, 8, 10 |
| AFL | `afl_eta` | 0.5, 1, 2, 4, 8 |
| q-FFL | `qffl_q` | 0.5, 1, 2, 4, 8 |
| FedMGDA+ | `fedmgda_min_weight` | 0, 0.025, 0.05, 0.1, 0.15 |
| FCFL | `fcfl_beta` | 0.5, 1, 2, 4, 8 |
| FedHEAL | `fedheal_alignment_floor` | 0.01, 0.025, 0.05, 0.1, 0.2 |
| FedCE | `fedce_offset` | 0.1, 0.25, 0.5, 1, 2 |
| Fed-LWR | `fedlwr_similarity_max` | 0.90, 0.95, 0.975, 0.99, 0.995 |
| EV1 | `penalty_weight` | 2, 4, 6, 8, 10 |
| qV1 | `penalty_weight` | 2, 4, 6, 8, 10 |

EV2, EV1-1, and EV1-2 are excluded from the primary comparison by the
pre-run study decision made on 2026-11-20. Their historical outputs are not
pooled into this protocol.

These grids adapt the paper's method-specific hyperparameter sweep to the
additional comparison methods. They are not claimed to be hyperparameter grids
specified by Xing et al. Methods without a tunable parameter remain single-run
methods and are not padded with artificial configurations.

## Seeds and test trajectory

- Run every configuration with seeds 0, 1, 2, 3, and 4.
- Evaluate the synchronized global model on the fixed test set after every
  communication round.
- Archive all per-round site Dice values and the exact run arguments.
- A run is complete only when all 30 test rows and the epoch-30 prediction file
  are present.

## Paper-style Top-20 reporting

For each method and seed:

1. Pool the 30 test checkpoints from every pre-registered configuration of
   that method.
2. Rank checkpoints by Overall Dice from highest to lowest.
3. Keep the top 20 checkpoints. Exact ties are resolved by lower paper EA,
   lower parameter value, and earlier epoch.
4. Pool the 20 selected checkpoints from each of the five seeds (100 values).
5. Report their mean and population standard deviation.

No single configuration is declared the selected configuration. The complete
per-configuration Top-20 summaries and their non-dominated Pareto frontier are
also mandatory. Results must not be reduced to only the most favorable weight.

This rule intentionally reproduces the paper's test-based Top-20 reporting.
It is not a validation/test-separated confirmatory protocol and must not be
described as one.

## Metrics

Let site test Dice values be `D_k`, site test sizes be `n_k`, and

```
Overall Dice = sum(n_k * D_k) / sum(n_k)
Paper EA = max_k abs(D_k - Overall Dice)
Worst-site Dice = min_k D_k
```

Paper EA follows Equation (1) and Equations (5)-(6) of Xing et al. It is not
`max(D_k) - min(D_k)`. Worst-site Dice is retained as a supplementary metric
for the present study but is not substituted for the paper's EA.

## Pareto comparison

A configuration is dominated when another configuration has both no lower
Overall Dice and no higher paper EA, with at least one strict improvement.
Report the complete non-dominated configuration set for every method. Figures
show Overall Dice versus paper EA; higher Dice and lower EA are preferred.

The paper states that minimum fairness gaps are considered above a performance
threshold but does not provide a reproducible numerical segmentation threshold
in the main article. Therefore this protocol does not invent a 95% or 98%
threshold. Any later threshold analysis must be explicitly labeled as a
separate, pre-registered sensitivity analysis and applied identically to all
methods.

## Statistical reporting

Report the five per-seed Top-20 means in addition to the pooled 100-checkpoint
mean and population standard deviation. If significance tests are added, state
their exact sampling unit and correction method. Do not mix checkpoint-level
observations with seed-level independent replicates.

The article is internally inconsistent about using a paired t test versus a
two-sided independent-samples t test. This protocol therefore does not silently
choose either as the primary claim. Seed-level effect sizes and uncertainty are
reported transparently.

## Interpretation

The main result is an accuracy-fairness trade-off, not a claim that an
algorithm has one universally optimal configuration. A method may be described
as better only where its Pareto frontier dominates or improves on another
method under an explicitly shared performance region. All five seeds, all
registered configurations, and all Top-20 selections remain auditable.
