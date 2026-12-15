# qV2 method definition

qV2 is the sole primary method in this repository. It extends qV1 without
replacing the inherited EV11/qV1 audit and rollback controller.

## 1. FedAvg base

For client sample counts $n_k$, the base aggregation weight is

$$
p_k = n_k / \sum_j n_j.
$$

These are standard FedAvg volume weights, not learned fairness weights.

## 2. qV1 weak-site coefficient

From the fixed training-data audit, let $d_k$ be site Dice and $\bar d$ the
unweighted site-macro mean. qV1 assigns nonzero control only to below-mean
sites. Its coefficient combines:

- normalized deficit $\max(0, \bar d-d_k)$;
- normalized Dice risk $(1-d_k)^q$;
- a windowed stagnation factor derived from recent accepted progress.

This is the component that keeps attention on a weak site when its improvement
has stalled.

## 3. qV2 signed deviation correction

qV2 computes

$$
\delta_k=d_k-\bar d, \qquad
g_k=-\delta_k / \max_j |\delta_j|.
$$

Thus $g_k>0$ for below-mean sites and $g_k<0$ for above-mean sites. The raw
corrected aggregation factor is

$$
f_k=\max(f_{min}, 1+\alpha w_k+\beta g_k),
$$

where $w_k$ is the qV1 weak-site coefficient, $\alpha$ is
`qv1_max_risk_gain`, $\beta$ is `qv2_gap_gain`, and $f_{min}$ is
`qv2_min_site_factor`. The candidate weights $p_k f_k$ are normalized, capped,
and blended with FedAvg according to audit reliability and trust.

If the audit controller is inactive, qV2 returns the exact FedAvg weights.

## 4. Safety and metric distinction

The inherited controller compares each synchronized candidate with the last
accepted reference using confidence-adjusted Overall Dice and Worst-site Dice.
Crossing either tolerance triggers immediate rollback. Otherwise, a persistent
weighted deterioration score can also trigger rollback. The gap term in that
internal score is the confidence-adjusted best-site minus worst-site Dice
range inherited from EV11/qV1.

That internal controller range is not the paper's reported EA. Formal reports
must use the locked definition

$$
EA = \max_k |d_k-\bar d|.
$$

Audits use fixed views of client training data. Formal validation and test data
must not be fed back into the controller.

## 5. Scope of the small-sample claim

qV2 was designed to be useful when site estimates are noisy and weak sites can
stall, but it has no explicit rule of the form “if sample ratio is 1%, change
the algorithm.” Any claim that qV2 is better at 1% or 5% must therefore be
supported by the locked multi-seed comparison, while large-sample performance
is a secondary empirical objective.
