# qV3 design

qV3 is a statistical-unit-aware revision of qV2 for heterogeneous federated
segmentation. It keeps qV2's weak-client progress controller, task-gradient
projection, trust region, and Overall/Worst-site non-degradation guards.

The changes address the mismatch between qV2's training controller and the
formal prostate evaluation:

- automatically audit complete patient volumes when the dataset exposes
  volume cases; otherwise treat each 2D image as an independent audit unit;
- use training or held-out validation cases only, never test feedback;
- compute Overall Dice using case counts and define paper EA as the maximum
  absolute site deviation from that Overall Dice;
- estimate uncertainty with patients as independent units and account for the
  covariance between a site mean and the Overall Dice containing that site;
- aggregate clients by training-case count from the first round, independent
  of both slice counts and the audit split;
- scale the client cap with client count (`0.5` for three clients and `1/3`
  for six clients under defaults);
- blend the signed paper-EA deviation with the signed best-to-worst site range,
  avoiding a dataset-specific choice between the two fairness signals;
- map `penalty_weight` directly to a bounded effective fairness-gradient share
  while retaining qV2's reliability-scaled minimum active intervention.

No dataset name selects an algorithmic path. qV3 remains a candidate method
and does not replace locked qV2 until the same implementation is validated
across all formal datasets and seeds.
