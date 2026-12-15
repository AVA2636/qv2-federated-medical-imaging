# Polyp Stratified 5% Comparison Protocol v2

## Purpose

This protocol constructs a small-data polyp segmentation setting while
preserving the original CVC/KVA client imbalance. It replaces the invalid v1
equal-client construction, whose 30/30 split caused all methods to converge to
all-background predictions.

## Data construction

- Source training pools: CVC 550 labelled images and KVA 900 labelled images.
- Formal small dataset: CVC 28 images and KVA 45 images (5% per client), 73 in
  total.
- Sampling is deterministic for seeds 0, 1, 2, 3, and 4.
- Within each client, images are ranked by mask foreground fraction and divided
  into four equal-frequency strata before sampling.
- Validation stage: 6 CVC and 9 KVA images are held out within the same strata;
  the remaining 22 CVC and 36 KVA images are used for training.
- Formal stage: validation images are reunited with training, so all 28 CVC and
  45 KVA images are used.
- The complete official test set is untouched and is used only for final
  evaluation.

This is an image-level small-data simulation. It must not be described as a
patient-level natural small cohort because patient/video identifiers are not
available in the source metadata.

## Methods and fixed comparison rule

The methods are FedAvg, FlexFair, AFL, q-FFL, FedMGDA+, FCFL, FedHEAL, FedCE,
Fed-LWR, EV1, EV1-1, EV1-2, EV2, and EV3. EV2-1 and NV variants are excluded. EV3 uses
the pre-registered 25-combination `penalty_weight` x `ev3_cka_strength` grid;
the other tunable methods retain their five meaningful candidates.

The candidate-budget rule (at most 25 meaningful candidates per tunable
method), five initial validation seeds, five formal seeds, 30-epoch budget,
epoch-30 evaluation, deterministic admission gate, 98% Overall/Worst-site
Dice floors, paired same-seed FedAvg non-degradation rule, fixed-eligibility
Bootstrap selection, independent formal seeds, tie-breaking, and paired
reporting rules follow the current v4.1 fundus
comparison protocol in `FUNDUS_COMPARISON_PROTOCOL_V1.md`.

If supplemental validation is required, seeds 10-14 are generated with the
same site- and lesion-size-stratified construction. Seeds 5-9 remain reserved
for formal training and are never used to select a configuration.

Before launching the full grid, FedAvg seed 0 must pass a stability gate on the
formal split: both client Dice values must be finite and strictly greater than
zero. A failed gate invalidates the shared training
configuration and prevents the full grid from starting.
