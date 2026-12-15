# qV2 primary-method lock

Locked on: 2026-11-21

`qV2` is the sole primary method for subsequent paper experiments and must be
reported as **qV2 (ours)**.

- `EV1` and `qV1` are development or ablation variants, not competing primary
  methods.
- Baseline tables must compare each baseline against qV2 when an `ours` column
  or paired statistical test is requested.
- Existing results keep their original method identifiers and protocol IDs.
- This designation does not alter the training, metric, Top-20, seed, or
  configuration-grid rules of `flexfair-paper-v1`.
- Changing the primary method requires explicit user approval and a new dated
  method-lock record; do not silently overwrite this lock.

The machine-readable source of truth is `OURS_METHOD_LOCK.json`.
