# EV3 design

EV3 keeps EV2 as the primary fairness method and uses Fed-LWR only as a
bounded server-side layer correction for the full fundus dataset.

1. EV2 computes the base client weights from Dice risk, one-sided fairness
   gradients, cumulative weak-client emphasis, and anti-starvation guards.
2. After a warmup, deterministic client training images are used to measure
   layer-wise linear CKA between each local model and an equal-weight anchor.
3. Fed-LWR `1 - CKA` weights are smoothed across rounds and shrunk according
   to the harmonic effective sample size.
4. Each layer blends the CKA signal into the EV2 weights inside a
   multiplicative trust region.
5. The current weak site's layer weight cannot fall below its EV2 base weight.
   CKA is disabled and its EMA reset whenever fairness is inactive or the weak
   site changes.

This design aims to reduce representation-level site imbalance without
trading away EV2's worst-site protection. It is a testable hypothesis, not a
guarantee that EA or Dice will improve; validation selection and formal seeds
remain necessary.

## Pre-registered full-fundus experiment

- EV3 jointly searches `penalty_weight` and its new CKA strength. The
  pre-registered grid is `{2, 4, 6, 8, 10}` x
  `{0, 0.25, 0.5, 0.75, 1}` (25 candidates).
- Strength 0 is the EV2-style fallback for each penalty weight and allows the
  validation protocol to reject CKA when it does not improve the trade-off.
- Five validation seeds, the two 98% performance floors, lowest-EA selection,
  five formal seeds, 30 epochs, and epoch-30 evaluation follow the current
  v2 fundus comparison protocol in `FUNDUS_COMPARISON_PROTOCOL_V1.md`.
