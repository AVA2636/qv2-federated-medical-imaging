# qV2: Small-Sample Fair Federated Medical Image Segmentation

qV2 is a fairness-aware federated learning method designed primarily for
small-sample medical image segmentation. It extends qV1 with signed
maximum-site-gap control while retaining weak-site progress safeguards and
Dice-floor rollback protection.

## Core idea

- Audit site-level Dice performance with uncertainty-aware statistics.
- Identify weak or stagnating sites instead of relying only on sample volume.
- Boost below-mean sites and restrain above-mean sites with bounded server
  aggregation adjustments.
- Reject updates that violate overall-Dice or worst-site-Dice safety floors.
- Fall back to ordinary FedAvg weights whenever the fairness audit is inactive.

The primary implementation is
`src/FedMethods/Fairness/Weighted/Public/QV2.py`. The locked method definition
is documented in `docs/QV2_PRIMARY_METHOD_LOCK.md`.

## Tests

```bash
python -m pytest tests/test_qv2.py tests/test_qv2_protocol.py
```

## Repository contents

- `src/`: training entry points, methods, datasets, and model definitions.
- `tests/`: unit and protocol tests.
- `scripts/`: experiment launch, preparation, and analysis utilities.
- `docs/`: method and experiment-protocol documentation.

Datasets, checkpoints, logs, and experiment outputs are intentionally excluded
from version control. This repository is intended to remain private while the
method and experiments are under active development.
