# EV1-1 Design

EV1-1 keeps EV1's Dice-risk FlexFair mainline but turns fairness into an
audited constraint rather than an always-on penalty.

## Control loop

1. Train clients with task loss.
2. Evaluate the synchronized global model on a fixed, augmentation-free view
   of each client's training data. The formal validation and test sets are
   never used as training feedback.
3. Define the internal controller gap as `max(site Dice) - min(site Dice)`.
   Activate fairness only when its confidence-adjusted lower bound exceeds the
   declared target. This controller gap is distinct from the paper-reported EA
   `max_k |Dice_k - macro_mean_Dice|`.
4. Give positive fairness coefficients only to sites below the current best
   site. Project a conflicting task direction away from the fairness direction.
5. Map `penalty_weight=w` to the explicit nominal fairness share `w/(1+w)`.
   Audit reliability and the trust region can only reduce that share.
6. Blend capped risk-aware aggregation with FedAvg using the same audited
   control strength.
7. Reject a synchronized candidate if its confidence-adjusted Overall Dice or
   Worst-site Dice falls below the best accepted training-audit floor by more
   than its declared tolerance. Rollback also shrinks the trust region.

Overall Dice in the controller is the macro mean of site Dice, matching the
formal comparison protocol rather than weighting large sites more heavily.

## Intended claims

The method targets performance-related client bias. It prioritizes credible
EA violations while protecting utility, but it does not guarantee simultaneous
improvement of test EA and Dice. That claim must be established with the fixed
validation/configuration protocol and independent formal test seeds.
