# qV1 Design

qV1 keeps EV1's Dice-risk fairness mainline and changes only how weak clients
are prioritized and how utility is protected.

## Training mechanism

- A client is weak only when its audited Dice is below the site-macro mean.
- The weak-client coefficient combines its normalized Dice deficit, its
  normalized Dice risk raised to fixed power `q`, and a progress gate.
- Progress uses a three-round sliding window. A rejected round is recorded as
  failed progress instead of leaving an old improvement estimate frozen.
- Weak-client control decays only after two consecutive successful rounds and
  retains a fixed minimum share instead of falling to zero.
- Strong clients always have coefficient zero. q-risk never boosts them.
- When credible disparity is active, weak-client control has a modest fixed
  floor of `0.15 * audit reliability`. This prevents rollback-shrunk trust
  from reducing effective control to near zero without overriding uncertainty.
- The same weak-only coefficient controls EV1's one-sided fairness gradient and
  a capped server aggregation correction blended with FedAvg.
- The first five rounds are task-only warmup. An early low EA is not a target.
- Every accepted round stores paired audit metrics and model state. A candidate
  is rolled back only for confidence-adjusted Overall Dice or Worst-site Dice
  degradation. EA alone never causes rollback.
- A rejected update resets the progress streak and can reactivate weak-client
  control. Trust shrinks only when an active fairness intervention caused the
  rejected update, not when task-only training failed.
- Overall Dice and Worst-site Dice are hard safety bands: small declines within
  their fixed tolerances are allowed, but exceeding either tolerance rolls back
  immediately. Otherwise, normalized Overall Dice, Worst-site Dice, and EA
  changes form a weighted score with weights `0.25`, `0.35`, and `0.40`.
- A negative weighted score must persist for two audits before triggering a
  weighted rollback. EA therefore has the largest objective weight, but cannot
  conceal a meaningful Worst-site Dice loss.
- After three consecutive rollbacks, qV1 enters a fixed two-accepted-round
  recovery period. Weighted EA rollback is paused during recovery while the
  Overall/Worst-site Dice safety bands remain active. The maximum rollback
  streak and recovery state are logged for every formal run.
- Audits use fixed views of client training data and never formal test data.

## Configuration objective

Only `penalty_weight` is selected from `{2, 4, 6, 8, 10}`. All q-risk and
progress parameters are fixed before validation. Across five validation seeds,
retain candidates satisfying both:

```
Overall Dice >= 0.98 * best validation Overall Dice
Worst-site Dice >= 0.98 * best validation Worst-site Dice
```

Among eligible candidates, select the lowest mean EA. Formal reporting uses
five fresh runs with the selected configuration and the epoch-30 global model.
