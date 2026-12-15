# Polyp Natural-Small Comparison Protocol v1

## Scope

This protocol compares FedAvg, FlexFair, AFL, q-FFL, FedMGDA+, FCFL,
FedHEAL, FedCE, Fed-LWR, EV1, and EV2 on a deliberately constructed small
polyp dataset. EV2-1, NV, NV2, and NV3 are excluded.

## Small-dataset construction

The source training pool contains 550 CVC and 900 KVA labelled images. For
each seed, the mask foreground fraction is used to divide each site into four
equal-frequency lesion-size strata. A deterministic seeded sample selects 30
images per site, balanced as evenly as possible across the four strata.

For validation-stage training, each selected site subset is split within every
lesion-size stratum into 24 training and 6 validation images (48/12 total over
the two sites). The held-out images are used only for configuration selection.
For formal training, the 24+6 images are reunited, giving 30 labelled images
per site and 60 total. The complete official test set remains untouched and is
used only after configuration selection.

Seeds 0, 1, 2, 3, and 4 define five reproducible small datasets. Every method
uses exactly the same files for a given seed.

## Matched training and selection

All methods use the same backbone, preprocessing, augmentation, optimizer,
learning-rate schedule, 30 epochs, local update budget, and epoch-30 model.
The candidate-budget, deterministic admission gate, stability-aware selection,
and independent formal-seed rules follow the current v4 fundus
comparison protocol in `FUNDUS_COMPARISON_PROTOCOL_V1.md`: each tunable method
has at most 25 meaningful candidates; retain candidates within 98% of the best
validation Overall Dice and Worst-site Dice, then select the lowest EA, with
ties broken by Worst-site Dice, Overall Dice, and the smaller parameter.

## Metrics and reporting

For site Dice values `D_CVC` and `D_KVA`:

```
Overall Dice = (D_CVC + D_KVA) / 2
Worst-site Dice = min(D_CVC, D_KVA)
EA = abs(D_CVC - D_KVA)
```

Report mean and sample standard deviation over five formal seeds. The same
formal seed is paired across methods. EV2 comparisons against FedAvg,
FlexFair, and AFL use paired differences, 95% confidence intervals, and a
paired Wilcoxon test with Holm correction. Fairness (lower EA) is primary,
subject to the two validation performance floors.
