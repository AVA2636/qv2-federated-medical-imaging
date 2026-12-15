# EV1-2 Design

EV1-2 extends EV1-1 with asymmetric weak-client-priority control. Its goal is
to raise weak-client Dice faster than strong-client Dice without deliberately
degrading a strong client.

## Fixed mechanism

- The weakest audited client receives coefficient 1.
- Other clients receive `normalized_deficit ** 2`; the best client receives 0.
- The aggregation correction uses the same coefficients and remains capped.
- A strong client keeps its task-gradient direction, but its step is reduced
  smoothly when credible EA exceeds the target. Maximum restraint is fixed at
  0.5 and is not tuned on validation data.
- The first five rounds are task-only warmup. Their low EA is never used as a
  fairness target and cannot trigger rollback.
- Safety uses one paired accepted reference containing Overall Dice,
  Worst-site Dice, EA, and the matching model state.
- A candidate is rejected only when Overall Dice or Worst-site Dice crosses a
  confidence-adjusted tolerance. EA worsening raises weak-client pressure and
  strong-client restraint but never rolls back an otherwise improving model.
- Trust grows only when an accepted candidate credibly improves EA.

## Protocol

Only `penalty_weight` is selected from `{2, 4, 6, 8, 10}`. Weakness power,
strong-client restraint, EA scale, and acceptance slack are fixed before
validation. Five validation seeds and five formal seeds follow the shared
comparison protocol. Formal test data never controls training or rollback.
