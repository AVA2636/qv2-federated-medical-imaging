#!/usr/bin/env python3
"""Run FS-EAFlex v1 on the paper's polyp 1% split.

The protocol matches the existing 1% comparison runs: seeds 0-4,
30 epochs, complete held-out test set, and one fixed v1 penalty weight.
"""

import argparse
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = "fs_eaflex_v1_polyp_1pct_20261114"


def complete(run_root, seed, epochs):
    for global_csv in run_root.rglob("model/global.csv") if run_root.exists() else []:
        args_path = global_csv.parent.parent / "args.txt"
        if not args_path.is_file():
            continue
        values = dict(
            line.partition(":")[::2]
            for line in args_path.read_text(encoding="utf-8").splitlines()
            if ":" in line
        )
        if (
            len(global_csv.read_text(encoding="utf-8").splitlines()) == epochs
            and values.get("experiment_id") == EXPERIMENT_ID
            and values.get("method") in ("spuflexfairv1", "spuflexfair_v1")
            and int(values.get("seed", -1)) == seed
            and int(values.get("sample_seed", -1)) == seed
            and abs(float(values.get("sample_ratio", -1)) - 0.01) < 1e-12
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--penalty-weight", type=float, default=5.0)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / "src"
    train_script = source_dir / "FedPublicTrain.py"
    data_root = Path(args.data_root).resolve()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    for index, seed in enumerate(seeds, 1):
        run_root = code_root / "output/public_small_sample/r0p01" / "spuflexfairv1" / f"s{seed}_w{args.penalty_weight:g}"
        if complete(run_root, seed, args.epochs):
            print(f"[{index}/{len(seeds)}] skip complete seed={seed}", flush=True)
            continue
        command = [
            args.python, str(train_script),
            "--datapath", str(data_root) + "/",
            "--test_data_path", str(data_root) + "/",
            "--public_dataset", "polyp",
            "--method", "spuflexfairv1",
            "--penalty_weight", str(args.penalty_weight),
            "--sample_ratio", "0.01",
            "--sample_seed", str(seed),
            "--seed", str(seed),
            "--epoch", str(args.epochs),
            "--num_workers", str(args.num_workers),
            "--start_test_epoch", "100",
            "--target_GPU", args.gpu,
            "--experiment_id", EXPERIMENT_ID,
        ]
        print(f"[{index}/{len(seeds)}] run seed={seed}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=source_dir, check=True)


if __name__ == "__main__":
    main()
