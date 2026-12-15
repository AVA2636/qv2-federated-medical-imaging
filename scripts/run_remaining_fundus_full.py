#!/usr/bin/env python3
"""Run the remaining matched full-split fundus baselines."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = "remaining_fundus_full_20261116"
METHODS = ("afl", "qffl", "fedmgda", "fcfl", "fedheal", "fedce", "fedlwr")
HUANG_METHODS = set(METHODS) - {"fedlwr"}


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(",") if value.strip()]


def read_args(path):
    return dict(
        line.partition(":")[::2]
        for line in path.read_text(encoding="utf-8").splitlines()
        if ":" in line
    )


def run_root(code_root, method, seed):
    return code_root / "output/fundus_full" / method / f"s{seed}_w0"


def is_complete(code_root, method, seed, epochs):
    root = run_root(code_root, method, seed)
    for global_csv in root.rglob("model/global.csv") if root.exists() else []:
        args_path = global_csv.parent.parent / "args.txt"
        if not args_path.is_file():
            continue
        try:
            values = read_args(args_path)
            with global_csv.open(newline="", encoding="utf-8") as handle:
                rows = [row for row in csv.reader(handle) if row]
            valid = (
                len(rows) == epochs
                and (global_csv.parent / f"epoch_{epochs}_PREC.csv").is_file()
                and values.get("experiment_id") == EXPERIMENT_ID
                and values.get("public_dataset") == "fundus"
                and values.get("method") == method
                and int(values.get("seed", "-1")) == seed
                and int(values.get("sample_seed", "-1")) == seed
                and abs(float(values.get("sample_ratio", "nan")) - 1.0) < 1e-12
                and int(values.get("fairness_step", "-1")) == 8
                and int(values.get("fedavg_match_spuv2_budget", "0")) == 1
                and (
                    method not in HUANG_METHODS
                    or values.get("performance_fair_variant")
                    == "task_adapted_huang2024"
                )
                and (
                    method != "fedlwr"
                    or values.get("fedlwr_variant") is not None
                )
            )
        except (OSError, ValueError):
            valid = False
        if valid:
            return True
    return False


def command_for(code_root, data_root, method, seed, args):
    return [
        args.python,
        str(code_root / "src/FedPublicTrain.py"),
        "--datapath", str(data_root) + "/",
        "--test_data_path", str(data_root) + "/",
        "--public_dataset", "fundus",
        "--method", method,
        "--sample_ratio", "1",
        "--sample_seed", str(seed),
        "--seed", str(seed),
        "--penalty_weight", "0",
        "--epoch", str(args.epochs),
        "--num_workers", str(args.num_workers),
        "--start_test_epoch", "100",
        "--target_GPU", args.gpu,
        "--fairness_step", "8",
        "--fedavg_match_spuv2_budget", "1",
        "--fairness_amp", "0",
        "--max_steps_per_epoch", str(args.max_steps_per_epoch),
        "--experiment_id", EXPERIMENT_ID,
    ]


def execute(code_root, data_root, method, seed, args, log_root):
    label = f"{method}_s{seed}"
    log_path = log_root / f"{label}.log"
    if is_complete(code_root, method, seed, args.epochs):
        print(f"[fundus-remaining] SKIP complete {label}", flush=True)
        return
    for attempt in range(1, args.attempts + 1):
        print(
            f"[fundus-remaining] START {label} attempt={attempt}",
            flush=True,
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[attempt {attempt}/{args.attempts}]\n")
            log.flush()
            completed = subprocess.run(
                command_for(code_root, data_root, method, seed, args),
                cwd=code_root / "src",
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and is_complete(
            code_root, method, seed, args.epochs
        ):
            print(f"[fundus-remaining] DONE {label}", flush=True)
            return
        print(
            f"[fundus-remaining] RETRY {label} rc={completed.returncode}",
            flush=True,
        )
    raise RuntimeError(f"failed after {args.attempts} attempts: {label}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.epochs != 30 and args.max_steps_per_epoch == 0:
        parser.error("formal protocol requires 30 epochs")
    if args.attempts < 1:
        parser.error("attempts must be positive")

    methods = parse_csv(args.methods, str)
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        parser.error(f"unsupported methods: {unknown}")
    seeds = parse_csv(args.seeds, int)
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / "logs/remaining_fundus_full_20261116"
    log_root.mkdir(parents=True, exist_ok=True)
    jobs = [(method, seed) for method in methods for seed in seeds]
    complete = sum(
        is_complete(code_root, method, seed, args.epochs)
        for method, seed in jobs
    )
    print(
        f"[fundus-remaining] AUDIT complete={complete}/{len(jobs)} "
        f"pending={len(jobs) - complete}",
        flush=True,
    )
    if args.audit_only:
        return
    for method, seed in jobs:
        execute(code_root, data_root, method, seed, args, log_root)
    print("[fundus-remaining] FORMAL_EXPERIMENT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
