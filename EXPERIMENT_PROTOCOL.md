# Locked Formal Experiment Protocol

Protocol ID: `flexfair-paper-v1`

Status: **LOCKED**

Locked on: 2026-11-21

This is the only current formal comparison protocol. It reproduces the
experimental reporting protocol described by Xing et al. (2025),
"Achieving flexible fairness metrics in federated medical imaging".
It must not be modified, replaced, or silently supplemented without the
user's explicit approval. Any approved change requires a new protocol ID;
existing results retain the protocol ID under which they were produced.

## 1. Data and model controls

Use the paper's fixed train/test splits. For fundus vessel segmentation:

| Site | Train | Test |
| --- | ---: | ---: |
| CHASE-DB1 | 21 | 7 |
| DRIVE | 20 | 20 |
| STARE | 15 | 5 |

For polyp segmentation:

| Site | Train | Test |
| --- | ---: | ---: |
| CVC-300 | 550 | 60 |
| Kvasir | 900 | 100 |

All methods within a dataset and task use the same architecture, learning
rate, batch size, number of epochs, data split, preprocessing, and evaluation
implementation. Segmentation uses the paper's SANet-based setup.

## 2. Method-specific configuration sweeps

There is no shared candidate-count limit. Each method is evaluated over its
complete, method-specific, pre-registered hyperparameter grid. Candidate
counts may differ between methods. A grid must be frozen before its test jobs
start and may not be expanded, reduced, or reordered after inspecting its
test results.

The exact grid and common training settings must be audited against the
paper's official code, supplementary information, and Source Data before a
run is labelled formal. Values not stated in the main paper must not be
invented.

FedAvg has no fairness trade-off parameter and therefore contributes one
configuration. Other methods sweep their method-defined trade-off parameter
or parameters as specified by their official implementation.

## 3. Seeds and test evaluation

Every registered configuration is run with five random seeds. There is no
validation-stage selection of one configuration and no configuration is
fixed from a single exploratory seed. All configurations and all five seeds
are retained in the formal result set.

For the paper-style plots and distributions, collect the Top-20 test results
across the registered configurations and random seeds, following the paper's
reporting convention. Plot the complete performance-fairness Pareto front;
do not select configurations using an unreported validation rule.

## 4. Metrics

For segmentation, report Dice as performance. Report the paper EA as:

```text
EA = max_k |Dice(site_k) - Overall mean Dice|
```

Dice is higher-is-better and EA is lower-is-better. Report Overall Dice,
Worst-site Dice, site-level Dice, and EA without changing the metric
definition between methods.

## 5. Tables, plots, and significance

- Pareto plots show the accuracy-fairness trade-off over all registered
  configurations.
- Distribution plots use the paper-style Top-20 test results.
- A result reported for one particular hyperparameter setting is summarized
  across five seeds with mean and standard deviation.
- When reporting the minimum fairness gap above a performance threshold, the
  threshold must be the one verified from the official code or Source Data
  and must be shared by all methods in that comparison.
- Statistical comparisons against the proposed method use the paper's
  two-sided independent-samples t-test; report exact p-values and treat
  `p < 0.05` as significant.

## 6. Provenance and exclusions

Every output directory and summary must record `protocol_id=flexfair-paper-v1`.
Results generated under the superseded validation-selection protocol must be
labelled preliminary and must not be mixed into formal paper-protocol tables.
The qV2 run started before this lock is therefore preliminary.

Any incomplete, retried, or failed run remains visible in the audit log. A
formal table may include only complete jobs with the correct dataset split,
method configuration, five-seed coverage, and metric implementation.

## 7. Change control

This protocol can change only after an explicit user request to change the
locked protocol. The change must create a new versioned protocol file and a
new protocol ID. Never overwrite the meaning of `flexfair-paper-v1`.

