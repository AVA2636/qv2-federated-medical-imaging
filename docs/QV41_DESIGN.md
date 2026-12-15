# qV4-1 Design Lock

qV4-1 preserves qV4 as a historical, reproducible method and removes the
range-versus-EA mixture introduced by qV3/qV4.

Its sole fairness signal is the paper EA: the maximum absolute site Dice
deviation from case-count-weighted Overall Dice. Sites below weighted Overall
receive a signed boost and sites above it receive a bounded restraint.

The method retains qV3's independent statistical units (images for ordinary
2D datasets and complete patient volumes when available), confidence-aware
EA, reliability gating, trust control, adaptive client cap, and training-case
aggregation. QV1's Overall Dice and Worst-site Dice utility guards remain in
force. Site range may be logged for diagnosis but never affects aggregation,
activation, or rollback.

The CLI method identifier is `qv41`; `qv4-1` is accepted as a display alias.
Existing qV4 results must not be relabelled as qV4-1.
