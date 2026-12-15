# Fundus Seed-0 Fixed-Configuration Protocol

## Status

This is the active protocol for the requested fundus rerun. It is a deliberate
extension of the FlexFair paper-style Top-20 reporting protocol: one exploration
seed selects a single method-specific configuration, and the selected
configuration is then frozen for the remaining seeds.

Results from this protocol must not be pooled with the earlier cross-
configuration Top-20 experiment.

## Data and matched training

- Use the fixed fundus `train.txt` and official `test.txt` at every site.
- Use the same backbone, preprocessing, augmentation, optimizer, learning-rate
  schedule, batch size, local-update budget, communication schedule, and 30
  epochs for every method.
- Use deterministic execution, data-loader workers 0, and one process per GPU.
- Exclude EV2, EV1-1, and EV1-2.

## Stage 1: seed-0 exploration

Run every pre-registered configuration with seed 0. For each configuration,
select its 20 checkpoints with the highest weighted Overall Dice and compute
the Top-20 means of Overall Dice, Worst-site Dice, and paper EA.

For each method:

1. Find the best seed-0 Top-20 Overall Dice among its configurations.
2. Retain configurations whose seed-0 Top-20 Overall Dice is at least 95% of
   that best value.
3. Select the retained configuration with the lowest seed-0 Top-20 paper EA.
4. Break exact ties by higher Worst-site Dice, higher Overall Dice, and then
   smaller parameter value.

FedAvg has one fixed configuration. The 95% threshold and tie-break rules are
fixed before this rerun starts and must not be changed after results are read.

## Stage 2: frozen configuration

Write the selected setting for every method to `selection.json`, then run only
that frozen setting with seeds 1, 2, 3, and 4. Seed 0 is retained as the
configuration-selection seed and is included in the paper-style descriptive
summary; it is not an independent confirmation seed.

## Final reporting

For the frozen setting of each method:

- take the 20 highest-Overall-Dice checkpoints separately from each seed;
- pool the five sets into 100 selected checkpoints;
- report mean and population standard deviation;
- retain the five per-seed Top-20 means for stability inspection.

Metrics follow the FlexFair paper definition:

```
Overall Dice = sum(n_k * site_dice_k) / sum(n_k)
Paper EA = max_k abs(site_dice_k - Overall Dice)
Worst-site Dice = min_k site_dice_k
```

This protocol reduces the multiple-configuration advantage in the final
comparison, but selecting from one seed is statistically less stable than
multi-seed configuration selection. Claims must identify seed 0 as the tuning
seed and seeds 1-4 as the fixed-configuration evaluation seeds.
