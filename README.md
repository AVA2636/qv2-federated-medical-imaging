# qV2: Fair Federated Medical Image Segmentation

This repository contains the locked **qV2 (ours)** implementation for public
medical-image segmentation datasets. It intentionally keeps only qV2, its
inheritance chain, and the two comparison methods needed to interpret it:
FedAvg and FlexFair/REx.

## What qV2 actually does

qV2 starts from ordinary FedAvg sample-volume weights. When a training-data
audit finds credible site disparity, it adds two bounded corrections:

1. qV1 weak-site control increases attention to below-mean sites whose Dice
   risk remains high or whose improvement has stalled.
2. qV2 signed gap control boosts below-macro-mean sites and restrains
   above-macro-mean sites in proportion to their deviation from the macro
   mean.

The corrected weights are normalized, capped, and blended with FedAvg. The
inherited EV11/qV1 controller audits fixed views of client training data and
rolls back synchronized updates that violate confidence-adjusted Overall Dice
or Worst-site Dice safety bands.

The design is motivated by small-sample instability, but qV2 does **not**
contain a direct sample-size switch or a guarantee that fewer samples always
produce a larger gain. Small-sample superiority is an experimental claim that
must be validated with the locked protocol.

The implementation chain is:

```text
QV2TrainPublic
  -> QV1TrainPublic
  -> EV11TrainPublic
  -> EV1TrainPublic
  -> FedAvgOOD_Weighted_Public_REx
```

See [docs/QV2_METHOD.md](docs/QV2_METHOD.md) for the equations and controller
logic. The primary-method designation is locked in
[docs/QV2_PRIMARY_METHOD_LOCK.md](docs/QV2_PRIMARY_METHOD_LOCK.md).

## Supported methods and datasets

- Methods: `fedavg`, `flexfair`, `qv2`
- Datasets: `polyp`, `fundus`, `cervical`, `prostate`, `isic`

No datasets, checkpoints, logs, experiment outputs, credentials, or private
medical data are stored in this repository.

## Installation

Python 3.10 or 3.11 is recommended. Install a PyTorch build compatible with
the server CUDA driver, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run a 1% stratified polyp experiment

The data root is supplied explicitly; there is no server-specific hard-coded
path. The same command shape applies to all three comparable methods.

```bash
python src/FedPublicTrain.py \
  --datapath /path/to/polyp/ \
  --test_data_path /path/to/polyp/ \
  --public_dataset polyp \
  --method qv2 \
  --sample_ratio 0.01 \
  --sample_seed 0 \
  --seed 0 \
  --epoch 30 \
  --target_GPU 0 \
  --run_output_root ./output/polyp_1pct
```

Replace `qv2` with `fedavg` or `flexfair` for a controlled comparison. FedAvg
still uses standard sample-volume aggregation weights; “no fairness weight”
does not mean “no aggregation weights.”

## Protocol status

`EXPERIMENT_PROTOCOL.md` is the current locked formal reporting protocol. It
requires every pre-registered configuration and five seeds; it does not permit
selecting one configuration after test inspection.

`scripts/run_qv2_protocol.py` is retained only to reproduce the earlier
validation-selected preliminary protocol. Its outputs must not be mixed into
formal `flexfair-paper-v1` tables.

## Tests

```bash
python -m pytest -q
```

The archive branch `archive/full-research-snapshot-20261215` preserves the
complete historical research tree that existed before this focused release.

## License

No open-source license has been granted yet. Public visibility alone does not
grant permission to reuse or redistribute the code; add an explicit license
before external release if reuse is intended.
